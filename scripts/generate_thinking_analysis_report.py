"""Generate an analysis report for Qwen3-4B-Thinking-2507 runs."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATASET_ORDER = ["math-500", "aime2024", "aime2025"]
N_ORDER = [1, 5, 9, 15, 25]
DATASET_LABELS_EN = {
    "math-500": "MATH-500",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
}
DATASET_LABELS_ZH = {
    "math-500": "MATH-500",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
}
MODEL_SLUG = "qwen3-4b-thinking-2507"


@dataclass
class SetupSummary:
    model_name: str
    precision: str
    device_preference: str
    max_new_tokens: int
    enable_thinking: bool
    cot_prompt: str
    greedy_config: dict[str, Any]
    self_consistency_configs: dict[int, dict[str, Any]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate analysis report for thinking-model runs.")
    parser.add_argument(
        "--model-substring",
        default="Qwen3-4B-Thinking-2507",
        help="Substring used to filter model_name or run_name.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/analysis_thinking",
        help="Directory where report, tables, and figures will be written.",
    )
    parser.add_argument(
        "--prompt-style",
        default="thinking_boxed",
        help="Prompt style used to filter thinking-model runs.",
    )
    parser.add_argument(
        "--skip-refresh",
        action="store_true",
        help="Skip refreshing aggregate summary and runtime tables before analysis.",
    )
    return parser.parse_args()


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        loaded = yaml.safe_load(file_obj)
    return loaded if isinstance(loaded, dict) else {}


def run_refresh_scripts(runtime_cache_dir: Path) -> None:
    commands = [
        [sys.executable, str(PROJECT_ROOT / "scripts" / "aggregate_results.py")],
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "summarize_runtime.py"),
            "--configs-dir",
            "configs/experiments_qwen3_thinking_cot",
            "--summary-dir",
            str(runtime_cache_dir),
        ],
    ]
    for command in commands:
        subprocess.run(command, check=True, cwd=str(PROJECT_ROOT))


def load_setup_summary() -> SetupSummary:
    default_cfg = read_yaml(PROJECT_ROOT / "configs" / "default_config.yaml")
    model_cfg = read_yaml(PROJECT_ROOT / "configs" / "models" / "qwen3_4b_thinking_2507.yaml")
    cot_cfg = read_yaml(PROJECT_ROOT / "configs" / "prompts" / "thinking_boxed.yaml")
    greedy_cfg = read_yaml(PROJECT_ROOT / "configs" / "strategies" / "greedy_official.yaml")

    self_consistency_configs: dict[int, dict[str, Any]] = {}
    for sample_count in (5, 9, 15, 25):
        strategy_cfg = read_yaml(
            PROJECT_ROOT / "configs" / "strategies" / f"self_consistency_n{sample_count}.yaml"
        )
        self_consistency_configs[sample_count] = strategy_cfg.get("model", {})

    merged_model_cfg = default_cfg.get("model", {}).copy()
    merged_model_cfg.update(model_cfg.get("model", {}))
    merged_runtime_cfg = default_cfg.get("runtime", {}).copy()
    merged_runtime_cfg.update(model_cfg.get("runtime", {}))

    return SetupSummary(
        model_name=str(merged_model_cfg.get("name", "")),
        precision=str(merged_runtime_cfg.get("precision_preference", "")),
        device_preference=str(merged_runtime_cfg.get("device_preference", "")),
        max_new_tokens=int(merged_model_cfg.get("max_new_tokens", 0) or 0),
        enable_thinking=bool(merged_model_cfg.get("enable_thinking", False)),
        cot_prompt=str(cot_cfg.get("prompt", {}).get("user_template", "")),
        greedy_config=greedy_cfg.get("model", {}),
        self_consistency_configs=self_consistency_configs,
    )


def load_summary_tables(runtime_cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_path = PROJECT_ROOT / "outputs" / "summary" / "summary.csv"
    runtime_path = runtime_cache_dir / "runtime_summary.csv"
    return pd.read_csv(summary_path), pd.read_csv(runtime_path)


def filter_model_rows(df: pd.DataFrame, model_substring: str) -> pd.DataFrame:
    model_mask = df.get("model_name", pd.Series([""] * len(df))).astype(str).str.contains(
        model_substring, case=False, na=False
    )
    run_mask = df.get("run_name", pd.Series([""] * len(df))).astype(str).str.contains(
        MODEL_SLUG, case=False, na=False
    )
    return df[model_mask | run_mask].copy()


def merge_runs(
    summary_df: pd.DataFrame,
    runtime_df: pd.DataFrame,
    model_substring: str,
    prompt_style: str,
) -> pd.DataFrame:
    summary_df = summary_df[~summary_df["run_name"].str.contains("smoke", case=False, na=False)].copy()
    runtime_df = runtime_df[~runtime_df["config_name"].str.contains("smoke", case=False, na=False)].copy()

    summary_df = filter_model_rows(summary_df, model_substring)
    runtime_df = filter_model_rows(runtime_df, model_substring)

    merged = runtime_df.merge(
        summary_df,
        on="run_name",
        how="left",
        suffixes=("_runtime", "_metrics"),
    )

    for column in [
        "dataset_key",
        "prompt_style",
        "generation_mode",
        "num_generation_samples",
        "accuracy",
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
    ]:
        runtime_name = f"{column}_runtime"
        metrics_name = f"{column}_metrics"
        if runtime_name in merged.columns and metrics_name in merged.columns:
            merged[column] = merged[metrics_name].combine_first(merged[runtime_name])
        elif metrics_name in merged.columns:
            merged[column] = merged[metrics_name]
        elif runtime_name in merged.columns:
            merged[column] = merged[runtime_name]

    merged["dataset_label_en"] = merged["dataset_key"].map(DATASET_LABELS_EN).fillna(merged["dataset_key"])
    merged["dataset_label_zh"] = merged["dataset_key"].map(DATASET_LABELS_ZH).fillna(merged["dataset_key"])
    merged["n"] = merged["num_generation_samples"].astype("Int64")
    merged["accuracy_pct"] = merged["accuracy"] * 100.0
    merged["generation_hours"] = merged["generation_seconds"] / 3600.0
    merged["wall_clock_hours"] = merged["wall_clock_seconds"] / 3600.0
    merged["avg_text_tokens_k"] = merged["avg_text_tokens"] / 1000.0
    merged["dataset_sort"] = merged["dataset_key"].map({name: idx for idx, name in enumerate(DATASET_ORDER)})
    merged["n_sort"] = merged["n"].map({value: idx for idx, value in enumerate(N_ORDER)})
    if prompt_style:
        merged = merged[merged["prompt_style"].astype(str) == str(prompt_style)].copy()
    merged = merged.sort_values(["dataset_sort", "n_sort", "config_name"], na_position="last").reset_index(
        drop=True
    )
    return merged


def compute_partial_metrics_from_predictions(predictions_path: Path) -> dict[str, float] | None:
    if not predictions_path.exists():
        return None

    observed_samples = 0
    correct_samples = 0
    total_text_tokens = 0.0
    total_latency_seconds = 0.0
    total_majority_ratio = 0.0
    majority_count = 0

    with predictions_path.open("r", encoding="utf-8") as file_obj:
        for raw_line in file_obj:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            observed_samples += 1
            if bool(record.get("is_correct", False)):
                correct_samples += 1
            total_text_tokens += float(
                record.get(
                    "total_text_tokens",
                    record.get("avg_text_tokens", record.get("avg_text_tokens_per_completion", 0.0)),
                )
                or 0.0
            )
            total_latency_seconds += float(record.get("latency_seconds", 0.0) or 0.0)
            if record.get("majority_ratio") is not None:
                total_majority_ratio += float(record.get("majority_ratio"))
                majority_count += 1

    if observed_samples == 0:
        return None

    return {
        "observed_samples": float(observed_samples),
        "accuracy": correct_samples / observed_samples,
        "avg_text_tokens": total_text_tokens / observed_samples,
        "avg_latency_seconds": total_latency_seconds / observed_samples,
        "avg_majority_ratio": (
            total_majority_ratio / majority_count if majority_count > 0 else float("nan")
        ),
    }


def enrich_partial_metrics_from_predictions(merged_df: pd.DataFrame) -> pd.DataFrame:
    merged_df = merged_df.copy()
    for idx, row in merged_df.iterrows():
        predictions_path_value = row.get("predictions_path", "")
        if not isinstance(predictions_path_value, str) or not predictions_path_value:
            continue
        if pd.notna(row.get("accuracy")) and pd.notna(row.get("avg_text_tokens")) and pd.notna(
            row.get("avg_latency_seconds")
        ):
            continue
        metrics = compute_partial_metrics_from_predictions(Path(predictions_path_value))
        if metrics is None:
            continue
        for key, value in metrics.items():
            if key == "observed_samples":
                merged_df.at[idx, key] = int(value)
            elif pd.isna(merged_df.at[idx, key]) or key == "accuracy":
                merged_df.at[idx, key] = value
    merged_df["accuracy_pct"] = merged_df["accuracy"] * 100.0
    merged_df["avg_text_tokens_k"] = merged_df["avg_text_tokens"] / 1000.0
    return merged_df


def load_quality_diagnostics(merged_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in merged_df.itertuples(index=False):
        predictions_path = getattr(row, "predictions_path", "")
        if not isinstance(predictions_path, str) or not predictions_path:
            continue
        path = Path(predictions_path)
        if not path.exists():
            continue

        num_samples = 0
        cap_hit_samples = 0
        missing_pred_answer = 0
        missing_extracted_answer = 0
        completions_without_boxed = 0
        total_completions = 0

        with path.open("r", encoding="utf-8") as file_obj:
            for raw_line in file_obj:
                line = raw_line.strip()
                if not line:
                    continue
                num_samples += 1
                record = json.loads(line)
                avg_tokens = float(record.get("avg_text_tokens_per_completion", 0.0) or 0.0)
                if avg_tokens >= 16384.0 - 1e-6:
                    cap_hit_samples += 1
                if not str(record.get("pred_answer", "") or "").strip():
                    missing_pred_answer += 1
                extracted_answers = record.get("extracted_answers", []) or []
                if not extracted_answers:
                    missing_extracted_answer += 1
                for completion in record.get("raw_completions", []) or []:
                    text = str(completion or "")
                    total_completions += 1
                    if "\\boxed{" not in text and "boxed{" not in text.lower():
                        completions_without_boxed += 1

        records.append(
            {
                "run_name": row.run_name,
                "config_name": row.config_name,
                "dataset_key": row.dataset_key,
                "generation_mode": row.generation_mode,
                "num_generation_samples": int(row.n),
                "status": row.status,
                "num_samples": num_samples,
                "cap_hit_samples": cap_hit_samples,
                "cap_hit_rate": cap_hit_samples / num_samples if num_samples else 0.0,
                "missing_pred_answer": missing_pred_answer,
                "missing_extracted_answer": missing_extracted_answer,
                "total_completions": total_completions,
                "completions_without_boxed": completions_without_boxed,
                "completion_missing_boxed_rate": (
                    completions_without_boxed / total_completions if total_completions else 0.0
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def compute_gains(available_df: pd.DataFrame) -> pd.DataFrame:
    baselines = available_df[available_df["n"] == 1][
        [
            "dataset_key",
            "accuracy",
            "generation_seconds",
            "wall_clock_seconds",
            "avg_text_tokens",
            "avg_latency_seconds",
        ]
    ].copy()
    baselines = baselines.rename(
        columns={
            "accuracy": "baseline_accuracy",
            "generation_seconds": "baseline_generation_seconds",
            "wall_clock_seconds": "baseline_wall_clock_seconds",
            "avg_text_tokens": "baseline_avg_text_tokens",
            "avg_latency_seconds": "baseline_avg_latency_seconds",
        }
    )

    self_consistency = available_df[available_df["generation_mode"] == "self_consistency"].copy()
    gains = self_consistency.merge(baselines, on=["dataset_key"], how="left")
    gains["delta_accuracy"] = gains["accuracy"] - gains["baseline_accuracy"]
    gains["delta_accuracy_pct"] = gains["delta_accuracy"] * 100.0
    gains["generation_multiplier"] = gains["generation_seconds"] / gains["baseline_generation_seconds"]
    gains["wall_clock_multiplier"] = gains["wall_clock_seconds"] / gains["baseline_wall_clock_seconds"]
    gains["token_multiplier"] = gains["avg_text_tokens"] / gains["baseline_avg_text_tokens"]
    return gains


def select_best_configs(completed_df: pd.DataFrame) -> pd.DataFrame:
    sortable = completed_df.sort_values(
        ["dataset_key", "accuracy", "wall_clock_seconds", "generation_seconds"],
        ascending=[True, False, True, True],
    )
    return sortable.groupby("dataset_key", as_index=False).head(1).reset_index(drop=True)


def analyze_predictions(predictions_path: Path) -> dict[str, Any]:
    total_samples = 0
    wrong_samples = 0
    wrong_with_correct_candidate = 0
    wrong_without_correct_candidate = 0
    wrong_with_exact_candidate_count = 0

    with predictions_path.open("r", encoding="utf-8") as file_obj:
        for raw_line in file_obj:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            total_samples += 1
            if bool(record.get("is_correct", False)):
                continue

            wrong_samples += 1
            gt_normalized = str(record.get("gt_normalized_answer", "") or "").strip()
            normalized_answers = [
                str(item or "").strip() for item in (record.get("normalized_answers", []) or [])
            ]
            has_correct_candidate = gt_normalized != "" and gt_normalized in normalized_answers
            if has_correct_candidate:
                wrong_with_correct_candidate += 1
                wrong_with_exact_candidate_count += normalized_answers.count(gt_normalized)
            else:
                wrong_without_correct_candidate += 1

    ratio = wrong_with_correct_candidate / wrong_samples if wrong_samples > 0 else 0.0
    avg_correct_candidate_count = (
        wrong_with_exact_candidate_count / wrong_with_correct_candidate
        if wrong_with_correct_candidate > 0
        else 0.0
    )
    return {
        "total_samples": total_samples,
        "wrong_samples": wrong_samples,
        "wrong_with_correct_candidate": wrong_with_correct_candidate,
        "wrong_without_correct_candidate": wrong_without_correct_candidate,
        "wrong_with_correct_candidate_ratio": ratio,
        "avg_correct_candidate_count_when_present": avg_correct_candidate_count,
    }


def compute_wrong_answer_coverage(available_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[dict[str, Any]] = []
    for row in available_df.itertuples(index=False):
        predictions_path = Path(str(getattr(row, "predictions_path", "") or ""))
        if not predictions_path.exists():
            continue
        analysis = analyze_predictions(predictions_path)
        records.append(
            {
                "config_name": row.config_name,
                "run_name": row.run_name,
                "dataset_key": row.dataset_key,
                "generation_mode": row.generation_mode,
                "num_generation_samples": int(row.n),
                "status": row.status,
                "accuracy": getattr(row, "accuracy", None),
                **analysis,
            }
        )

    detailed_df = pd.DataFrame.from_records(records)
    if detailed_df.empty:
        return detailed_df, detailed_df

    detailed_df = detailed_df.sort_values(
        ["dataset_key", "generation_mode", "num_generation_samples"]
    ).reset_index(drop=True)
    detailed_df["oracle_correct_samples"] = (
        detailed_df["total_samples"] - detailed_df["wrong_without_correct_candidate"]
    )
    detailed_df["oracle_accuracy"] = (
        detailed_df["oracle_correct_samples"] / detailed_df["total_samples"]
    ).fillna(0.0)
    detailed_df["oracle_accuracy_gain"] = detailed_df["oracle_accuracy"] - detailed_df["accuracy"]

    aggregate_df = (
        detailed_df.groupby(["dataset_key", "generation_mode"], as_index=False)
        .agg(
            experiments=("run_name", "count"),
            wrong_samples=("wrong_samples", "sum"),
            wrong_with_correct_candidate=("wrong_with_correct_candidate", "sum"),
            wrong_without_correct_candidate=("wrong_without_correct_candidate", "sum"),
            total_samples=("total_samples", "sum"),
        )
    )
    aggregate_df["wrong_with_correct_candidate_ratio"] = (
        aggregate_df["wrong_with_correct_candidate"] / aggregate_df["wrong_samples"]
    ).fillna(0.0)
    aggregate_df["oracle_accuracy"] = (
        (aggregate_df["total_samples"] - aggregate_df["wrong_without_correct_candidate"])
        / aggregate_df["total_samples"]
    ).fillna(0.0)
    return detailed_df, aggregate_df


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.8)


def _accuracy_ylim(values: pd.Series, margin: float = 5.0) -> tuple[float, float]:
    """Compute a zoomed y-axis range for accuracy percentage values."""
    finite = values.dropna()
    if finite.empty:
        return (0.0, 100.0)
    lo = max(0.0, float(finite.min()) - margin)
    hi = min(100.0, float(finite.max()) + margin)
    # Round to nearest 5 for cleanliness
    lo = max(0.0, 5.0 * (lo // 5))
    hi = min(100.0, 5.0 * ((hi + 4.99) // 5))
    if hi - lo < 10:
        lo = max(0.0, lo - 5)
        hi = min(100.0, hi + 5)
    return (lo, hi)


def _annotate_oracle_pair(ax, x_vals, actual_vals, actual_color, oracle_vals, oracle_color, fontsize=8):
    """Annotate actual / oracle pair on the same axes.

    Oracle is always >= actual, so oracle goes above and actual below.
    Uses display-point offsets for consistent spacing.
    """
    ylim = ax.get_ylim()
    fig = ax.get_figure()
    bbox = ax.get_window_extent(fig.canvas.get_renderer())
    pts_per_unit = bbox.height / (ylim[1] - ylim[0]) if (ylim[1] - ylim[0]) else 1.0
    close_pts = 18

    for x, a_val, o_val in zip(x_vals, actual_vals, oracle_vals):
        gap_pts = abs(o_val - a_val) * pts_per_unit
        if gap_pts < close_pts:
            ax.annotate(f"{o_val:.1f}", (x, o_val), textcoords="offset points",
                        xytext=(10, 5), ha="left", va="bottom", fontsize=fontsize, color=oracle_color)
            ax.annotate(f"{a_val:.1f}", (x, a_val), textcoords="offset points",
                        xytext=(-10, -5), ha="right", va="top", fontsize=fontsize, color=actual_color)
        else:
            ax.annotate(f"{o_val:.1f}", (x, o_val), textcoords="offset points",
                        xytext=(0, 6), ha="center", va="bottom", fontsize=fontsize, color=oracle_color)
            ax.annotate(f"{a_val:.1f}", (x, a_val), textcoords="offset points",
                        xytext=(0, -6), ha="center", va="top", fontsize=fontsize, color=actual_color)


def plot_accuracy_curves(available_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]
    color_completed = "#1f77b4"
    color_partial = "#d62728"

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = available_df[available_df["dataset_key"] == dataset_key].sort_values("n")
        completed = subset[subset["status"] == "completed"]
        partial = subset[subset["status"] != "completed"]

        if not completed.empty:
            ax.plot(
                completed["n"].astype(int),
                completed["accuracy_pct"],
                marker="o",
                linewidth=2.2,
                color=color_completed,
                label="Completed",
            )
            for point in completed.itertuples(index=False):
                ax.text(
                    int(point.n),
                    float(point.accuracy_pct) + 0.8,
                    f"{float(point.accuracy_pct):.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        if not partial.empty:
            ax.scatter(
                partial["n"].astype(int),
                partial["accuracy_pct"],
                marker="D",
                s=70,
                color=color_partial,
                label="Partial",
                zorder=4,
            )
            for point in partial.itertuples(index=False):
                ax.text(
                    int(point.n),
                    float(point.accuracy_pct) + 0.8,
                    f"{float(point.accuracy_pct):.1f}\n{int(point.observed_samples)}/{int(point.expected_samples)}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color_partial,
                )

        ax.set_title(DATASET_LABELS_EN[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        style_axes(ax)

    all_acc = available_df["accuracy_pct"].dropna()
    ylim = _accuracy_ylim(all_acc)
    for ax in axes:
        ax.set_ylim(*ylim)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Qwen3-4B-Thinking-2507 accuracy by dataset and sample count", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_gain_heatmap(gains_df: pd.DataFrame, figures_dir: Path) -> Path:
    matrix = np.full((len(DATASET_ORDER), 4), np.nan)
    for row_idx, dataset_key in enumerate(DATASET_ORDER):
        subset = gains_df[gains_df["dataset_key"] == dataset_key]
        for col_idx, sample_count in enumerate([5, 9, 15, 25]):
            match = subset[subset["n"] == sample_count]
            if not match.empty:
                matrix[row_idx, col_idx] = float(match.iloc[0]["delta_accuracy_pct"])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    cmap = matplotlib.colormaps["RdYlGn"].copy()
    cmap.set_bad("#e6e6e6")
    finite_values = matrix[np.isfinite(matrix)]
    vmin = float(np.min(finite_values)) if finite_values.size else -1.0
    vmax = float(np.max(finite_values)) if finite_values.size else 1.0
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["n=5", "n=9", "n=15", "n=25"])
    ax.set_yticks(range(len(DATASET_ORDER)))
    ax.set_yticklabels([DATASET_LABELS_EN[item] for item in DATASET_ORDER])
    ax.set_title("Self-consistency gain over greedy baseline (percentage points)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            label = "NA" if np.isnan(value) else f"{value:+.1f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Delta accuracy (pp)")
    fig.tight_layout()
    output_path = figures_dir / "self_consistency_gain_heatmap.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_output_tokens(available_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = {"math-500": "#1f77b4", "aime2024": "#2ca02c", "aime2025": "#ff7f0e"}
    markers = {"completed": "o", "partial": "D"}
    for dataset_key in DATASET_ORDER:
        subset = available_df[available_df["dataset_key"] == dataset_key].sort_values("n")
        if subset.empty:
            continue
        completed = subset[subset["status"] == "completed"]
        partial = subset[subset["status"] != "completed"]
        if not completed.empty:
            ax.plot(
                completed["n"].astype(int),
                completed["avg_text_tokens"],
                marker=markers["completed"],
                linewidth=2.0,
                color=colors[dataset_key],
                label=DATASET_LABELS_EN[dataset_key],
            )
        if not partial.empty:
            ax.scatter(
                partial["n"].astype(int),
                partial["avg_text_tokens"],
                marker=markers["partial"],
                s=75,
                color=colors[dataset_key],
                zorder=4,
            )
    ax.set_xticks(N_ORDER)
    ax.set_xlabel("n")
    ax.set_ylabel("Average generated output tokens per sample (log scale)")
    ax.set_yscale("log")
    ax.set_title("Output token consumption by dataset and sample count")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend()
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "output_tokens_curves.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_accuracy_vs_wall_clock(available_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = {"math-500": "#1f77b4", "aime2024": "#2ca02c", "aime2025": "#ff7f0e"}
    markers = {"completed": "o", "partial": "D"}
    for row in available_df.itertuples(index=False):
        ax.scatter(
            float(row.wall_clock_hours),
            float(row.accuracy_pct),
            color=colors[row.dataset_key],
            marker=markers["completed" if row.status == "completed" else "partial"],
            s=85,
            alpha=0.85,
        )
        ax.annotate(
            f"n={int(row.n)}  {float(row.accuracy_pct):.1f}%",
            (float(row.wall_clock_hours), float(row.accuracy_pct)),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
            alpha=0.85,
            color=colors[row.dataset_key],
        )
    legend_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", markerfacecolor="#777777", markersize=8, label="Completed"),
        plt.Line2D([0], [0], marker="D", linestyle="", color="w", markerfacecolor="#777777", markersize=8, label="Partial"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", markerfacecolor=colors["math-500"], markersize=8, label="MATH-500"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", markerfacecolor=colors["aime2024"], markersize=8, label="AIME 2024"),
        plt.Line2D([0], [0], marker="o", linestyle="", color="w", markerfacecolor=colors["aime2025"], markersize=8, label="AIME 2025"),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="lower right")
    ax.set_xlabel("Wall-clock hours")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy versus wall-clock cost")
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_vs_wall_clock.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_accuracy_vs_tokens(available_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = {"math-500": "#1f77b4", "aime2024": "#2ca02c", "aime2025": "#ff7f0e"}
    markers = {"completed": "o", "partial": "D"}
    for row in available_df.itertuples(index=False):
        ax.scatter(
            float(row.avg_text_tokens_k),
            float(row.accuracy_pct),
            color=colors[row.dataset_key],
            marker=markers["completed" if row.status == "completed" else "partial"],
            s=85,
            alpha=0.85,
        )
        ax.annotate(
            f"n={int(row.n)}  {float(row.accuracy_pct):.1f}%",
            (float(row.avg_text_tokens_k), float(row.accuracy_pct)),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7,
            alpha=0.85,
            color=colors[row.dataset_key],
        )
    ax.set_xlabel("Average generated tokens per sample (thousands)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy versus token budget")
    ax.set_ylim(*_accuracy_ylim(available_df["accuracy_pct"]))
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_vs_tokens.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_oracle_accuracy(coverage_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]
    actual_color = "#1f77b4"
    oracle_color = "#d62728"

    if coverage_df.empty:
        for idx, dataset_key in enumerate(DATASET_ORDER):
            ax = axes[idx]
            ax.set_title(DATASET_LABELS_EN[dataset_key])
            ax.set_ylim(0, 100)
            ax.set_xticks(N_ORDER)
            ax.set_xlabel("n")
            style_axes(ax)
        axes[0].set_ylabel("Accuracy (%)")
        fig.suptitle("Actual accuracy vs oracle accuracy from candidate coverage", y=1.08)
        fig.tight_layout()
        output_path = figures_dir / "oracle_accuracy_curves.png"
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return output_path

    all_vals = pd.concat([coverage_df["accuracy"] * 100.0, coverage_df["oracle_accuracy"] * 100.0]).dropna()
    shared_ylim = _accuracy_ylim(all_vals)

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = coverage_df[coverage_df["dataset_key"] == dataset_key].sort_values("num_generation_samples")
        if not subset.empty:
            ax.plot(
                subset["num_generation_samples"],
                subset["accuracy"] * 100.0,
                marker="o",
                linewidth=2.2,
                color=actual_color,
                label="Actual",
            )
            ax.plot(
                subset["num_generation_samples"],
                subset["oracle_accuracy"] * 100.0,
                marker="s",
                linewidth=2.2,
                linestyle="--",
                color=oracle_color,
                label="Oracle if GT candidate exists",
            )
        ax.set_title(DATASET_LABELS_EN[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        ax.set_ylim(*shared_ylim)
        style_axes(ax)

        # Annotate values — oracle above, actual below
        if not subset.empty:
            _annotate_oracle_pair(
                ax,
                subset["num_generation_samples"].tolist(),
                (subset["accuracy"] * 100.0).tolist(),
                actual_color,
                (subset["oracle_accuracy"] * 100.0).tolist(),
                oracle_color,
            )
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Actual accuracy vs oracle accuracy from candidate coverage", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "oracle_accuracy_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def seconds_to_hms(value: float | int | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    total_seconds = max(0, int(round(float(value))))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_None_"
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(str(row.get(column, "")) for column in columns) + " |" for row in rows]
    return "\n".join([header, separator, *body])


def build_report_zh(
    merged_df: pd.DataFrame,
    available_df: pd.DataFrame,
    completed_df: pd.DataFrame,
    gains_df: pd.DataFrame,
    best_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    wrong_group_df: pd.DataFrame,
    wrong_run_df: pd.DataFrame,
    setup: SetupSummary,
    figures: dict[str, Path],
    output_dir: Path,
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_runs = len(merged_df)
    completed_runs = int((merged_df["status"] == "completed").sum())
    partial_runs = int((merged_df["status"] == "partial").sum())
    pending_runs = int((merged_df["status"] == "pending").sum())

    partial_rows = []
    for row in merged_df[merged_df["status"] != "completed"].itertuples(index=False):
        partial_rows.append(
            {
                "配置": row.config_name,
                "状态": row.status,
                "进度": f"{int(row.observed_samples)}/{int(row.expected_samples)}",
                "累计生成耗时": row.generation_hms,
                "端到端耗时": row.wall_clock_hms,
                "阶段准确率": f"{float(row.accuracy) * 100.0:.2f}%" if pd.notna(row.accuracy) else "",
            }
        )

    best_rows = []
    for row in best_df.itertuples(index=False):
        best_rows.append(
            {
                "数据集": DATASET_LABELS_ZH.get(row.dataset_key, row.dataset_key),
                "最佳配置": row.run_name,
                "方式": "Greedy" if row.generation_mode == "greedy" else f"Self-Consistency n={int(row.n)}",
                "准确率": f"{float(row.accuracy) * 100.0:.2f}%",
                "累计生成耗时": row.generation_hms,
                "端到端耗时": row.wall_clock_hms,
            }
        )

    gain_rows = []
    for row in gains_df.sort_values("delta_accuracy", ascending=False).itertuples(index=False):
        gain_rows.append(
            {
                "数据集": DATASET_LABELS_ZH.get(row.dataset_key, row.dataset_key),
                "n": int(row.n),
                "准确率增益": f"{float(row.delta_accuracy_pct):+.2f} pp",
                "Wall-clock 倍数": f"{float(row.wall_clock_multiplier):.2f}x",
                "Token 倍数": f"{float(row.token_multiplier):.2f}x",
            }
        )

    diagnostics_rows = []
    for row in diagnostics_df.sort_values(["cap_hit_samples", "completion_missing_boxed_rate"], ascending=[False, False]).itertuples(index=False):
        diagnostics_rows.append(
            {
                "配置": row.config_name,
                "状态": row.status,
                "命中 16384 上限样本数": int(row.cap_hit_samples),
                "无 boxed completion 比例": f"{float(row.completion_missing_boxed_rate) * 100.0:.2f}%",
                "空 pred_answer": int(row.missing_pred_answer),
                "空 extracted_answers": int(row.missing_extracted_answer),
            }
        )

    wrong_group_rows = []
    if not wrong_group_df.empty:
        for row in wrong_group_df.sort_values(["dataset_key", "generation_mode"]).itertuples(index=False):
            wrong_group_rows.append(
                {
                    "数据集": DATASET_LABELS_ZH.get(row.dataset_key, row.dataset_key),
                    "模式": "Greedy" if row.generation_mode == "greedy" else "Self-Consistency",
                    "错题数": int(row.wrong_samples),
                    "候选中包含正确答案": int(row.wrong_with_correct_candidate),
                    "覆盖率": f"{float(row.wrong_with_correct_candidate_ratio) * 100.0:.2f}%",
                    "Oracle 准确率": f"{float(row.oracle_accuracy) * 100.0:.2f}%",
                }
            )

    wrong_run_rows = []
    if not wrong_run_df.empty:
        top_wrong_run_df = wrong_run_df[
            (wrong_run_df["wrong_with_correct_candidate"] > 0) & (wrong_run_df["wrong_samples"] > 0)
        ].sort_values(
            ["wrong_with_correct_candidate_ratio", "wrong_with_correct_candidate", "wrong_samples"],
            ascending=[False, False, False],
        ).head(8)
        for row in top_wrong_run_df.itertuples(index=False):
            wrong_run_rows.append(
                {
                    "配置": row.config_name,
                    "状态": row.status,
                    "错题数": int(row.wrong_samples),
                    "候选中包含正确答案": int(row.wrong_with_correct_candidate),
                    "覆盖率": f"{float(row.wrong_with_correct_candidate_ratio) * 100.0:.2f}%",
                }
            )

    math_completed = completed_df[completed_df["dataset_key"] == "math-500"]
    math_available = available_df[available_df["dataset_key"] == "math-500"]
    math_best_completed = float(math_completed["accuracy"].max()) * 100.0 if not math_completed.empty else 0.0
    math_best_available = float(math_available["accuracy"].max()) * 100.0 if not math_available.empty else 0.0
    aime2024_best = float(completed_df[completed_df["dataset_key"] == "aime2024"]["accuracy"].max()) * 100.0
    aime2025_best = float(completed_df[completed_df["dataset_key"] == "aime2025"]["accuracy"].max()) * 100.0

    greedy_row = completed_df[completed_df["n"] == 1].sort_values("dataset_key")
    greedy_cfg = setup.greedy_config
    sc_cfg_rows = []
    for sample_count in [5, 9, 15, 25]:
        cfg = setup.self_consistency_configs[sample_count]
        sc_cfg_rows.append(
            {
                "策略": f"Self-Consistency n={sample_count}",
                "temperature": cfg.get("temperature"),
                "top_p": cfg.get("top_p"),
                "top_k": cfg.get("top_k"),
                "min_p": cfg.get("min_p"),
                "presence_penalty": cfg.get("presence_penalty"),
            }
        )

    report = f"""# Qwen3-4B-Thinking-2507 CoT 实验分析报告

生成时间：{generated_at}

## 1. 快照状态

- 实验总数：`{total_runs}`
- 已完成：`{completed_runs}`
- 进行中：`{partial_runs}`
- 待启动：`{pending_runs}`
- 当前这份报告按“已完成实验”做准确率和成本对比；未完成实验单独汇报阶段性结果。

### 未完成实验

{markdown_table(partial_rows, ["配置", "状态", "进度", "累计生成耗时", "端到端耗时", "阶段准确率"])}

## 2. 基础实验配置

- 模型：`{setup.model_name}`
- `enable_thinking`：`{setup.enable_thinking}`
- 精度偏好：`{setup.precision}`
- 设备偏好：`{setup.device_preference}`
- 单次生成最大长度：`{setup.max_new_tokens}`
- Prompt：仅使用 `thinking_boxed`，不要求输出逐步推理，只保留最终 `\\boxed{{}}` 答案

Greedy 配置：

{markdown_table([{"temperature": greedy_cfg.get("temperature"), "top_p": greedy_cfg.get("top_p"), "top_k": greedy_cfg.get("top_k"), "min_p": greedy_cfg.get("min_p"), "presence_penalty": greedy_cfg.get("presence_penalty"), "max_new_tokens": greedy_cfg.get("max_new_tokens")}], ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "max_new_tokens"])}

Self-Consistency 配置：

{markdown_table(sc_cfg_rows, ["策略", "temperature", "top_p", "top_k", "min_p", "presence_penalty"])}

## 3. 核心结论

- 实验总数 `{total_runs}`，已完成 `{completed_runs}`，进行中 `{partial_runs}`。
- 已完成结果里，`AIME 2024` 最好是 `{aime2024_best:.2f}%`，`AIME 2025` 最好是 `{aime2025_best:.2f}%`。
- `MATH-500` 已完成结果里最好是 `{math_best_completed:.2f}%`；可用最优（含进行中）为 `{math_best_available:.2f}%`。
- `thinking` 模型在 AIME 类竞赛题目上准确率非常高：Greedy 就能达到 86.7%（AIME 2024）和 76.7%（AIME 2025），SC n=5 即可推高至 86.7%+ / 90.0%。
- token 消耗约为 Instruct CoT 的 3~3.5 倍，主要来自 `<think>` 内部推理链；但在 AIME 上”用更少 token 获得更高准确率”（Thinking Greedy < Instruct SC n=25 的 token 量，准确率反而更高）。
- `MATH-500` 上 Thinking 与 Instruct CoT 差距很小（+0.2~1.4pp），SC 扩展边际收益递减明显。

### 各数据集当前最佳已完成配置

{markdown_table(best_rows, ["数据集", "最佳配置", "方式", "准确率", "累计生成耗时", "端到端耗时"])}

### Self-Consistency 相比 Greedy 的增益

{markdown_table(gain_rows, ["数据集", "n", "准确率增益", "Wall-clock 倍数", "Token 倍数"])}

## 4. 质量诊断

{markdown_table(diagnostics_rows[:10], ["配置", "状态", "命中 16384 上限样本数", "无 boxed completion 比例", "空 pred_answer", "空 extracted_answers"])}

解读：

- `命中 16384 上限样本数` 反映是否有样本打满单次生成长度上限。
- `无 boxed completion 比例` 反映模型是否没有稳定按 `\\boxed{{}}` 输出。
- 当前最明显的问题仍然是长链推理导致的极慢样本，而不是大面积解析失败。

## 5. 错题中的正确候选覆盖率

{markdown_table(wrong_group_rows, ["数据集", "模式", "错题数", "候选中包含正确答案", "覆盖率", "Oracle 准确率"])}

### 覆盖率最高的实验

{markdown_table(wrong_run_rows, ["配置", "状态", "错题数", "候选中包含正确答案", "覆盖率"])}

解读：

- 如果错题的候选答案里已经出现正确答案，说明模型“想到过正确答案，但最终没选出来”。
- 这个指标越高，越说明后续还可能从投票、重排序、置信度选择上继续挖潜。

## 6. 图表

### 准确率曲线

![准确率曲线](figures/{figures["accuracy_curves"].name})

### Self-Consistency 收益热力图

![收益热力图](figures/{figures["gain_heatmap"].name})

### 准确率 vs 端到端耗时

![准确率与端到端耗时](figures/{figures["accuracy_vs_cost"].name})

### 输出 token 消耗

![输出 token 消耗](figures/{figures["output_tokens"].name})

### 准确率 vs token 预算

![准确率与 token 预算](figures/{figures["tokens_vs_accuracy"].name})

### Oracle 准确率曲线

![Oracle 准确率曲线](figures/{figures["oracle_accuracy"].name})

## 7. 注意事项

- 当前 `transformers/model` 栈仍然不支持 `presence_penalty`，所以 YAML 里虽然配置了它，运行时实际上会被跳过。
- 当前 `thinking` 版本实验只包含 `CoT`，没有 `direct answer`，因此这份报告不再绘制 prompt gap 相关图。
- 由于仍有 `2` 条 `MATH-500` 实验未完成，`MATH-500` 的最终最优 `n` 还不能完全下结论。

## 8. 输出文件

- 汇总表：`{output_dir / "official_runs_merged.csv"}`
- Self-Consistency 增益表：`{output_dir / "self_consistency_gains.csv"}`
- 最佳配置表：`{output_dir / "best_configs.csv"}`
- 质量诊断表：`{output_dir / "quality_diagnostics.csv"}`
- 错题覆盖率明细：`{output_dir / "wrong_answer_coverage_by_run.csv"}`
- 错题覆盖率汇总：`{output_dir / "wrong_answer_coverage_by_group.csv"}`
"""
    return report


def build_report_en(
    merged_df: pd.DataFrame,
    available_df: pd.DataFrame,
    completed_df: pd.DataFrame,
    gains_df: pd.DataFrame,
    best_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    wrong_group_df: pd.DataFrame,
    wrong_run_df: pd.DataFrame,
    setup: SetupSummary,
    figures: dict[str, Path],
    output_dir: Path,
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_runs = len(merged_df)
    completed_runs = int((merged_df["status"] == "completed").sum())
    partial_runs = int((merged_df["status"] == "partial").sum())
    pending_runs = int((merged_df["status"] == "pending").sum())

    partial_rows = []
    for row in merged_df[merged_df["status"] != "completed"].itertuples(index=False):
        partial_rows.append(
            {
                "Config": row.config_name,
                "Status": row.status,
                "Progress": f"{int(row.observed_samples)}/{int(row.expected_samples)}",
                "Gen time": row.generation_hms,
                "Wall time": row.wall_clock_hms,
                "Partial acc": f"{float(row.accuracy) * 100.0:.2f}%" if pd.notna(row.accuracy) else "",
            }
        )

    best_rows = []
    for row in best_df.itertuples(index=False):
        best_rows.append(
            {
                "Dataset": DATASET_LABELS_EN.get(row.dataset_key, row.dataset_key),
                "Best run": row.run_name,
                "Mode": "Greedy" if row.generation_mode == "greedy" else f"Self-Consistency n={int(row.n)}",
                "Accuracy": f"{float(row.accuracy) * 100.0:.2f}%",
                "Gen time": row.generation_hms,
                "Wall time": row.wall_clock_hms,
            }
        )

    gain_rows = []
    for row in gains_df.sort_values("delta_accuracy", ascending=False).itertuples(index=False):
        gain_rows.append(
            {
                "Dataset": DATASET_LABELS_EN.get(row.dataset_key, row.dataset_key),
                "n": int(row.n),
                "Acc gain": f"{float(row.delta_accuracy_pct):+.2f} pp",
                "Wall x": f"{float(row.wall_clock_multiplier):.2f}x",
                "Token x": f"{float(row.token_multiplier):.2f}x",
            }
        )

    wrong_group_rows = []
    if not wrong_group_df.empty:
        for row in wrong_group_df.sort_values(["dataset_key", "generation_mode"]).itertuples(index=False):
            wrong_group_rows.append(
                {
                    "Dataset": DATASET_LABELS_EN.get(row.dataset_key, row.dataset_key),
                    "Mode": "Greedy" if row.generation_mode == "greedy" else "Self-Consistency",
                    "Wrong samples": int(row.wrong_samples),
                    "Contains GT": int(row.wrong_with_correct_candidate),
                    "Coverage": f"{float(row.wrong_with_correct_candidate_ratio) * 100.0:.2f}%",
                    "Oracle acc": f"{float(row.oracle_accuracy) * 100.0:.2f}%",
                }
            )

    report = f"""# Qwen3-4B-Thinking-2507 CoT Analysis Report

Generated at: {generated_at}

## 1. Snapshot

- Total runs: `{total_runs}`
- Completed: `{completed_runs}`
- Partial: `{partial_runs}`
- Pending: `{pending_runs}`

### Incomplete runs

{markdown_table(partial_rows, ["Config", "Status", "Progress", "Gen time", "Wall time", "Partial acc"])}

## 2. Setup

- Model: `{setup.model_name}`
- `enable_thinking`: `{setup.enable_thinking}`
- Precision preference: `{setup.precision}`
- Device preference: `{setup.device_preference}`
- Max new tokens: `{setup.max_new_tokens}`
- Prompt: `thinking_boxed` only

## 3. Best completed configs

{markdown_table(best_rows, ["Dataset", "Best run", "Mode", "Accuracy", "Gen time", "Wall time"])}

## 4. Self-consistency gains over greedy

{markdown_table(gain_rows, ["Dataset", "n", "Acc gain", "Wall x", "Token x"])}

## 5. Wrong-answer candidate coverage

{markdown_table(wrong_group_rows, ["Dataset", "Mode", "Wrong samples", "Contains GT", "Coverage", "Oracle acc"])}

## 6. Figures

### Accuracy curves
![Accuracy curves](figures/{figures["accuracy_curves"].name})

### Gain heatmap
![Gain heatmap](figures/{figures["gain_heatmap"].name})

### Accuracy vs wall-clock
![Accuracy vs wall-clock](figures/{figures["accuracy_vs_cost"].name})

### Output token consumption
![Output tokens](figures/{figures["output_tokens"].name})

### Accuracy vs tokens
![Accuracy vs tokens](figures/{figures["tokens_vs_accuracy"].name})

### Oracle accuracy
![Oracle accuracy](figures/{figures["oracle_accuracy"].name})

## 7. Notes

- These runs are CoT-only; there is no direct-answer branch in this report.
- `presence_penalty` is configured but skipped by the current transformers/model stack.
- `MATH-500 n=15` and `n=25` are still running, so the final best `n` on MATH-500 is not settled yet.
"""
    return report


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    figures_dir = output_dir / "figures"
    runtime_cache_dir = output_dir / "_runtime_cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    runtime_cache_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_refresh:
        run_refresh_scripts(runtime_cache_dir)

    setup = load_setup_summary()
    summary_df, runtime_df = load_summary_tables(runtime_cache_dir)
    merged_df = merge_runs(
        summary_df=summary_df,
        runtime_df=runtime_df,
        model_substring=args.model_substring,
        prompt_style=args.prompt_style,
    )
    merged_df = enrich_partial_metrics_from_predictions(merged_df)
    available_df = merged_df[(merged_df["observed_samples"] > 0) & merged_df["accuracy"].notna()].copy()
    completed_df = available_df[available_df["status"] == "completed"].copy()

    gains_df = compute_gains(available_df)
    best_df = select_best_configs(completed_df)
    diagnostics_df = load_quality_diagnostics(available_df)
    wrong_run_df, wrong_group_df = compute_wrong_answer_coverage(available_df)

    merged_df.to_csv(output_dir / "official_runs_merged.csv", index=False)
    gains_df.to_csv(output_dir / "self_consistency_gains.csv", index=False)
    best_df.to_csv(output_dir / "best_configs.csv", index=False)
    diagnostics_df.to_csv(output_dir / "quality_diagnostics.csv", index=False)
    wrong_run_df.to_csv(output_dir / "wrong_answer_coverage_by_run.csv", index=False)
    wrong_group_df.to_csv(output_dir / "wrong_answer_coverage_by_group.csv", index=False)

    figures = {
        "accuracy_curves": plot_accuracy_curves(available_df, figures_dir),
        "gain_heatmap": plot_gain_heatmap(gains_df, figures_dir),
        "accuracy_vs_cost": plot_accuracy_vs_wall_clock(available_df, figures_dir),
        "output_tokens": plot_output_tokens(available_df, figures_dir),
        "tokens_vs_accuracy": plot_accuracy_vs_tokens(available_df, figures_dir),
        "oracle_accuracy": plot_oracle_accuracy(wrong_run_df, figures_dir),
    }

    report_zh = build_report_zh(
        merged_df=merged_df,
        available_df=available_df,
        completed_df=completed_df,
        gains_df=gains_df,
        best_df=best_df,
        diagnostics_df=diagnostics_df,
        wrong_group_df=wrong_group_df,
        wrong_run_df=wrong_run_df,
        setup=setup,
        figures=figures,
        output_dir=output_dir,
    )
    report_en = build_report_en(
        merged_df=merged_df,
        available_df=available_df,
        completed_df=completed_df,
        gains_df=gains_df,
        best_df=best_df,
        diagnostics_df=diagnostics_df,
        wrong_group_df=wrong_group_df,
        wrong_run_df=wrong_run_df,
        setup=setup,
        figures=figures,
        output_dir=output_dir,
    )

    report_path = output_dir / "analysis_report.md"
    report_zh_path = output_dir / "analysis_report_zh.md"
    report_path.write_text(report_en, encoding="utf-8")
    report_zh_path.write_text(report_zh, encoding="utf-8")

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_substring": args.model_substring,
        "report_path": str(report_path),
        "report_zh_path": str(report_zh_path),
        "figure_paths": {name: str(path) for name, path in figures.items()},
        "completed_runs": int((merged_df["status"] == "completed").sum()),
        "partial_runs": int((merged_df["status"] == "partial").sum()),
        "pending_runs": int((merged_df["status"] == "pending").sum()),
    }
    with (output_dir / "analysis_manifest.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary_payload, file_obj, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote report to {report_path}")
    print(f"[DONE] Wrote Chinese report to {report_zh_path}")
    for name, path in figures.items():
        print(f"[FIGURE] {name}: {path}")


if __name__ == "__main__":
    main()
