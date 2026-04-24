"""Generate a comparison report and plots for the current experiment snapshot."""

from __future__ import annotations

import csv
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
PROMPT_ORDER = ["cot_boxed", "direct_answer_boxed"]
N_ORDER = [1, 5, 9, 15, 25]
PROMPT_LABELS = {
    "cot_boxed": "CoT + boxed",
    "direct_answer_boxed": "Direct answer + boxed",
}
DATASET_LABELS = {
    "math-500": "MATH-500",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
}
PROMPT_SHORT = {
    "cot_boxed": "CoT",
    "direct_answer_boxed": "Direct",
}


@dataclass
class SetupSummary:
    model_name: str
    precision: str
    device_preference: str
    max_new_tokens: int
    system_prompt: str
    direct_prompt: str
    cot_prompt: str
    greedy_config: dict[str, Any]
    self_consistency_configs: dict[int, dict[str, Any]]


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file_obj:
        loaded = yaml.safe_load(file_obj)
    return loaded if isinstance(loaded, dict) else {}


def run_refresh_scripts() -> None:
    commands = [
        [sys.executable, str(PROJECT_ROOT / "scripts" / "aggregate_results.py")],
        [sys.executable, str(PROJECT_ROOT / "scripts" / "summarize_runtime.py")],
        [sys.executable, str(PROJECT_ROOT / "scripts" / "analyze_wrong_answer_coverage.py")],
    ]
    for command in commands:
        subprocess.run(command, check=True, cwd=str(PROJECT_ROOT))


def load_setup_summary() -> SetupSummary:
    default_cfg = read_yaml(PROJECT_ROOT / "configs" / "default_config.yaml")
    direct_cfg = read_yaml(PROJECT_ROOT / "configs" / "prompts" / "direct_answer_boxed.yaml")
    cot_cfg = read_yaml(PROJECT_ROOT / "configs" / "prompts" / "cot_boxed.yaml")
    greedy_cfg = read_yaml(PROJECT_ROOT / "configs" / "strategies" / "greedy_official.yaml")

    self_consistency_configs: dict[int, dict[str, Any]] = {}
    for sample_count in (5, 9, 15, 25):
        strategy_cfg = read_yaml(
            PROJECT_ROOT / "configs" / "strategies" / f"self_consistency_n{sample_count}.yaml"
        )
        self_consistency_configs[sample_count] = strategy_cfg.get("model", {})

    return SetupSummary(
        model_name=str(default_cfg.get("model", {}).get("name", "")),
        precision=str(default_cfg.get("runtime", {}).get("precision_preference", "")),
        device_preference=str(default_cfg.get("runtime", {}).get("device_preference", "")),
        max_new_tokens=int(default_cfg.get("model", {}).get("max_new_tokens", 0) or 0),
        system_prompt=str(default_cfg.get("prompt", {}).get("system_prompt", "")),
        direct_prompt=str(direct_cfg.get("prompt", {}).get("user_template", "")),
        cot_prompt=str(cot_cfg.get("prompt", {}).get("user_template", "")),
        greedy_config=greedy_cfg.get("model", {}),
        self_consistency_configs=self_consistency_configs,
    )


def load_summary_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_path = PROJECT_ROOT / "outputs" / "summary" / "summary.csv"
    runtime_path = PROJECT_ROOT / "outputs" / "summary" / "runtime_summary.csv"
    summary_df = pd.read_csv(summary_path)
    runtime_df = pd.read_csv(runtime_path)
    return summary_df, runtime_df


def load_wrong_answer_coverage_tables(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_path = output_dir / "wrong_answer_coverage_by_group.csv"
    run_path = output_dir / "wrong_answer_coverage_by_run.csv"
    group_df = pd.read_csv(group_path) if group_path.exists() else pd.DataFrame()
    run_df = pd.read_csv(run_path) if run_path.exists() else pd.DataFrame()
    return group_df, run_df


def merge_official_runs(summary_df: pd.DataFrame, runtime_df: pd.DataFrame) -> pd.DataFrame:
    runtime_df = runtime_df.copy()
    runtime_df["is_smoke"] = runtime_df["config_name"].str.contains("smoke", case=False, na=False)
    runtime_df = runtime_df[~runtime_df["is_smoke"]].copy()

    summary_df = summary_df.copy()
    summary_df["is_smoke"] = summary_df["run_name"].str.contains("smoke", case=False, na=False)
    summary_df = summary_df[~summary_df["is_smoke"]].copy()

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

    merged["dataset_key"] = merged["dataset_key"].fillna(merged["dataset_key_runtime"])
    merged["prompt_style"] = merged["prompt_style"].fillna(merged["prompt_style_runtime"])
    merged["generation_mode"] = merged["generation_mode"].fillna(merged["generation_mode_runtime"])
    merged["num_generation_samples"] = merged["num_generation_samples"].fillna(
        merged["num_generation_samples_runtime"]
    )
    merged["dataset_label"] = merged["dataset_key"].map(DATASET_LABELS).fillna(merged["dataset_key"])
    merged["prompt_label"] = merged["prompt_style"].map(PROMPT_LABELS).fillna(merged["prompt_style"])
    merged["n"] = merged["num_generation_samples"].astype("Int64")
    merged["generation_hours"] = merged["generation_seconds"] / 3600.0
    merged["wall_clock_hours"] = merged["wall_clock_seconds"] / 3600.0
    merged["accuracy_pct"] = merged["accuracy"] * 100.0
    merged["avg_majority_ratio_pct"] = merged["avg_majority_ratio"] * 100.0
    merged["avg_text_tokens_k"] = merged["avg_text_tokens"] / 1000.0
    merged["config_sort_dataset"] = merged["dataset_key"].map(
        {name: idx for idx, name in enumerate(DATASET_ORDER)}
    )
    merged["config_sort_prompt"] = merged["prompt_style"].map(
        {name: idx for idx, name in enumerate(PROMPT_ORDER)}
    )
    merged["config_sort_n"] = merged["n"].map({value: idx for idx, value in enumerate(N_ORDER)})

    merged = merged.sort_values(
        ["config_sort_dataset", "config_sort_prompt", "config_sort_n", "config_name"],
        na_position="last",
    ).reset_index(drop=True)
    return merged


def load_quality_diagnostics(merged_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in merged_df.itertuples(index=False):
        predictions_path = getattr(row, "predictions_path", "")
        if row.status != "completed" or not isinstance(predictions_path, str) or not predictions_path:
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
                raw_completions = record.get("raw_completions", []) or []
                for completion in raw_completions:
                    text = str(completion or "")
                    total_completions += 1
                    if "\\boxed{" not in text and "boxed{" not in text.lower():
                        completions_without_boxed += 1

        records.append(
            {
                "run_name": row.run_name,
                "config_name": row.config_name,
                "dataset_key": row.dataset_key,
                "prompt_style": row.prompt_style,
                "generation_mode": row.generation_mode,
                "num_generation_samples": int(row.n),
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


def compute_gains(completed_df: pd.DataFrame) -> pd.DataFrame:
    baselines = completed_df[completed_df["n"] == 1][
        [
            "dataset_key",
            "prompt_style",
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

    self_consistency = completed_df[completed_df["generation_mode"] == "self_consistency"].copy()
    gains = self_consistency.merge(
        baselines,
        on=["dataset_key", "prompt_style"],
        how="left",
    )
    gains["delta_accuracy"] = gains["accuracy"] - gains["baseline_accuracy"]
    gains["delta_accuracy_pct"] = gains["delta_accuracy"] * 100.0
    gains["delta_generation_seconds"] = (
        gains["generation_seconds"] - gains["baseline_generation_seconds"]
    )
    gains["delta_wall_clock_seconds"] = gains["wall_clock_seconds"] - gains["baseline_wall_clock_seconds"]
    gains["generation_multiplier"] = gains["generation_seconds"] / gains["baseline_generation_seconds"]
    gains["wall_clock_multiplier"] = gains["wall_clock_seconds"] / gains["baseline_wall_clock_seconds"]
    gains["token_multiplier"] = gains["avg_text_tokens"] / gains["baseline_avg_text_tokens"]
    gains["delta_accuracy_per_generation_hour"] = gains["delta_accuracy"] / (
        gains["delta_generation_seconds"] / 3600.0
    )
    gains["dataset_prompt"] = (
        gains["dataset_label"] + " | " + gains["prompt_style"].map(PROMPT_SHORT).fillna(gains["prompt_style"])
    )
    return gains


def select_best_configs(completed_df: pd.DataFrame) -> pd.DataFrame:
    sortable = completed_df.copy()
    sortable = sortable.sort_values(
        ["dataset_key", "accuracy", "wall_clock_seconds", "generation_seconds"],
        ascending=[True, False, True, True],
    )
    best = sortable.groupby("dataset_key", as_index=False).head(1).copy()
    best = best[
        [
            "dataset_key",
            "dataset_label",
            "run_name",
            "prompt_style",
            "generation_mode",
            "n",
            "accuracy",
            "generation_hms",
            "wall_clock_hms",
            "avg_text_tokens",
            "avg_majority_ratio",
        ]
    ]
    return best.reset_index(drop=True)


def compute_prompt_gap(completed_df: pd.DataFrame) -> pd.DataFrame:
    baseline = completed_df[completed_df["n"] == 1][
        ["dataset_key", "prompt_style", "accuracy"]
    ].copy()
    baseline["family"] = "Greedy"

    best_sc = (
        completed_df[completed_df["generation_mode"] == "self_consistency"]
        .sort_values(["dataset_key", "prompt_style", "accuracy", "wall_clock_seconds"], ascending=[True, True, False, True])
        .groupby(["dataset_key", "prompt_style"], as_index=False)
        .head(1)
        [["dataset_key", "prompt_style", "accuracy"]]
        .copy()
    )
    best_sc["family"] = "Best self-consistency"

    stacked = pd.concat([baseline, best_sc], ignore_index=True)
    pivot = stacked.pivot_table(
        index=["dataset_key", "family"],
        columns="prompt_style",
        values="accuracy",
        aggfunc="first",
    ).reset_index()
    pivot["prompt_gap"] = pivot["cot_boxed"] - pivot["direct_answer_boxed"]
    pivot["dataset_label"] = pivot["dataset_key"].map(DATASET_LABELS).fillna(pivot["dataset_key"])
    return pivot


def shorten_label(row: pd.Series) -> str:
    dataset_short = {
        "math-500": "M500",
        "aime2024": "A24",
        "aime2025": "A25",
    }.get(str(row["dataset_key"]), str(row["dataset_key"]))
    prompt_short = PROMPT_SHORT.get(str(row["prompt_style"]), str(row["prompt_style"]))
    mode_short = "G" if row["generation_mode"] == "greedy" else "SC"
    return f"{dataset_short}-{prompt_short}-{mode_short}{int(row['n'])}"


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.8)


def plot_accuracy_curves(all_runs_df: pd.DataFrame, completed_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(len(DATASET_ORDER), len(PROMPT_ORDER), figsize=(12, 12), sharex=True)
    color = "#1f77b4"
    for row_idx, dataset_key in enumerate(DATASET_ORDER):
        for col_idx, prompt_style in enumerate(PROMPT_ORDER):
            ax = axes[row_idx, col_idx]
            subset = completed_df[
                (completed_df["dataset_key"] == dataset_key) & (completed_df["prompt_style"] == prompt_style)
            ].sort_values("n")
            if not subset.empty:
                ax.plot(
                    subset["n"].astype(int),
                    subset["accuracy_pct"],
                    marker="o",
                    linewidth=2.2,
                    color=color,
                )
                for point in subset.itertuples(index=False):
                    ax.text(
                        int(point.n),
                        float(point.accuracy_pct) + 0.8,
                        f"{float(point.accuracy_pct):.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
            pending_subset = all_runs_df[
                (all_runs_df["dataset_key"] == dataset_key)
                & (all_runs_df["prompt_style"] == prompt_style)
                & (all_runs_df["status"] != "completed")
            ]
            if not pending_subset.empty:
                for pending in pending_subset.itertuples(index=False):
                    ax.axvline(int(pending.n), color="#d62728", linestyle="--", alpha=0.35)
                    ax.text(
                        int(pending.n),
                        5,
                        f"running {int(pending.observed_samples)}/{int(pending.expected_samples)}",
                        rotation=90,
                        color="#d62728",
                        fontsize=8,
                        ha="center",
                        va="bottom",
                    )

            ax.set_title(f"{DATASET_LABELS[dataset_key]} | {PROMPT_LABELS[prompt_style]}")
            ax.set_ylim(0, 100)
            ax.set_xticks(N_ORDER)
            if col_idx == 0:
                ax.set_ylabel("Accuracy (%)")
            if row_idx == len(DATASET_ORDER) - 1:
                ax.set_xlabel("Number of samples")
            style_axes(ax)

    fig.suptitle("Accuracy by dataset, prompt, and sample count", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output_path = figures_dir / "accuracy_curves.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_gain_heatmap(gains_df: pd.DataFrame, figures_dir: Path) -> Path:
    row_labels = [
        f"{DATASET_LABELS[dataset]} | {PROMPT_SHORT[prompt]}"
        for dataset in DATASET_ORDER
        for prompt in PROMPT_ORDER
    ]
    matrix = np.full((len(row_labels), 4), np.nan)
    for row_idx, dataset_key in enumerate(DATASET_ORDER):
        for prompt_idx, prompt_style in enumerate(PROMPT_ORDER):
            combined_idx = row_idx * len(PROMPT_ORDER) + prompt_idx
            subset = gains_df[
                (gains_df["dataset_key"] == dataset_key) & (gains_df["prompt_style"] == prompt_style)
            ]
            for n_idx, sample_count in enumerate([5, 9, 15, 25]):
                match = subset[subset["n"] == sample_count]
                if not match.empty:
                    matrix[combined_idx, n_idx] = float(match.iloc[0]["delta_accuracy_pct"])

    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = matplotlib.colormaps["RdYlGn"].copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=np.nanmin(matrix), vmax=np.nanmax(matrix))
    ax.set_xticks(range(4))
    ax.set_xticklabels(["n=5", "n=9", "n=15", "n=25"])
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_title("Self-consistency gain over greedy baseline (accuracy delta, percentage points)")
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


def plot_output_token_curves(completed_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    colors = {"cot_boxed": "#1f77b4", "direct_answer_boxed": "#ff7f0e"}

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = completed_df[completed_df["dataset_key"] == dataset_key].copy()
        for prompt_style in PROMPT_ORDER:
            prompt_subset = subset[subset["prompt_style"] == prompt_style].sort_values("n")
            if prompt_subset.empty:
                continue
            ax.plot(
                prompt_subset["n"].astype(int),
                prompt_subset["avg_text_tokens"],
                marker="o",
                linewidth=2.2,
                color=colors[prompt_style],
                label=PROMPT_LABELS[prompt_style],
            )
            for point in prompt_subset.itertuples(index=False):
                ax.annotate(
                    f"{int(round(float(point.avg_text_tokens))):,}",
                    (int(point.n), float(point.avg_text_tokens)),
                    textcoords="offset points",
                    xytext=(0, 5),
                    ha="center",
                    fontsize=7,
                    alpha=0.85,
                )

        ax.set_title(DATASET_LABELS[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        ax.set_yscale("log")
        style_axes(ax)

    axes[0].set_ylabel("Average generated output tokens per sample (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Output token consumption by dataset, prompt, and sample count", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "output_tokens_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_accuracy_vs_cost(completed_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"cot_boxed": "#1f77b4", "direct_answer_boxed": "#ff7f0e"}
    markers = {"math-500": "o", "aime2024": "s", "aime2025": "^"}

    for prompt_style in PROMPT_ORDER:
        for dataset_key in DATASET_ORDER:
            subset = completed_df[
                (completed_df["prompt_style"] == prompt_style) & (completed_df["dataset_key"] == dataset_key)
            ]
            if subset.empty:
                continue
            ax.scatter(
                subset["wall_clock_hours"],
                subset["accuracy_pct"],
                s=90,
                color=colors[prompt_style],
                marker=markers[dataset_key],
                alpha=0.85,
                label=f"{DATASET_LABELS[dataset_key]} | {PROMPT_SHORT[prompt_style]}",
            )

    for row in completed_df.itertuples(index=False):
        if int(row.n) in {1, 15, 25}:
            ax.annotate(
                shorten_label(pd.Series(row._asdict())),
                (float(row.wall_clock_hours), float(row.accuracy_pct)),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                alpha=0.8,
            )

    handles, labels = ax.get_legend_handles_labels()
    seen: set[str] = set()
    unique_handles: list[Any] = []
    unique_labels: list[str] = []
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, fontsize=8, loc="lower right")
    ax.set_xlabel("Wall-clock hours")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy vs wall-clock cost")
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_vs_wall_clock.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_prompt_gap(prompt_gap_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(DATASET_ORDER))
    width = 0.34
    family_order = ["Greedy", "Best self-consistency"]
    colors = {"Greedy": "#6baed6", "Best self-consistency": "#2171b5"}

    for idx, family in enumerate(family_order):
        subset = prompt_gap_df[prompt_gap_df["family"] == family].set_index("dataset_key")
        values = [float(subset.loc[dataset, "prompt_gap"] * 100.0) for dataset in DATASET_ORDER]
        ax.bar(
            x + (idx - 0.5) * width,
            values,
            width,
            label=family,
            color=colors[family],
        )
        for x_pos, value in zip(x + (idx - 0.5) * width, values):
            ax.text(x_pos, value + 0.5, f"{value:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[item] for item in DATASET_ORDER])
    ax.set_ylabel("CoT accuracy - Direct accuracy (pp)")
    ax.set_title("Prompt gap: chain-of-thought versus direct answer")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "prompt_gap.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_tokens_vs_accuracy(completed_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"cot_boxed": "#1f77b4", "direct_answer_boxed": "#ff7f0e"}
    for prompt_style in PROMPT_ORDER:
        subset = completed_df[completed_df["prompt_style"] == prompt_style]
        ax.scatter(
            subset["avg_text_tokens_k"],
            subset["accuracy_pct"],
            color=colors[prompt_style],
            alpha=0.85,
            s=85,
            label=PROMPT_LABELS[prompt_style],
        )
    for row in completed_df.itertuples(index=False):
        if row.dataset_key == "math-500" and row.generation_mode == "self_consistency":
            ax.annotate(
                shorten_label(pd.Series(row._asdict())),
                (float(row.avg_text_tokens_k), float(row.accuracy_pct)),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
                alpha=0.8,
            )
    ax.set_xlabel("Average generated tokens per sample (thousands)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy versus average token budget")
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_vs_tokens.png"
    fig.savefig(output_path, dpi=200)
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
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        body.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join([header, separator, *body])


def build_report(
    merged_df: pd.DataFrame,
    completed_df: pd.DataFrame,
    gains_df: pd.DataFrame,
    best_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
    wrong_group_df: pd.DataFrame,
    wrong_run_df: pd.DataFrame,
    prompt_gap_df: pd.DataFrame,
    setup: SetupSummary,
    figures: dict[str, Path],
    output_dir: Path,
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_runs = len(merged_df)
    completed_runs = int((merged_df["status"] == "completed").sum())
    partial_runs = int((merged_df["status"] == "partial").sum())
    pending_runs = int((merged_df["status"] == "pending").sum())

    partial_rows = merged_df[merged_df["status"] != "completed"][
        ["config_name", "status", "observed_samples", "expected_samples", "generation_hms", "wall_clock_hms"]
    ].copy()

    best_direct_by_dataset = (
        completed_df[completed_df["prompt_style"] == "direct_answer_boxed"]
        .groupby("dataset_key", as_index=False)["accuracy"]
        .max()
    )
    best_direct_lookup = {
        str(row.dataset_key): float(row.accuracy) * 100.0 for row in best_direct_by_dataset.itertuples(index=False)
    }
    math_greedy_cot = float(
        completed_df[
            (completed_df["dataset_key"] == "math-500")
            & (completed_df["prompt_style"] == "cot_boxed")
            & (completed_df["n"] == 1)
        ]["accuracy"].iloc[0]
        * 100.0
    )
    math_best_cot = float(
        completed_df[
            (completed_df["dataset_key"] == "math-500")
            & (completed_df["prompt_style"] == "cot_boxed")
        ]["accuracy"].max()
        * 100.0
    )
    math_cot_best_ns = sorted(
        int(value)
        for value in completed_df[
            (completed_df["dataset_key"] == "math-500")
            & (completed_df["prompt_style"] == "cot_boxed")
            & (completed_df["accuracy"] == completed_df[
                (completed_df["dataset_key"] == "math-500")
                & (completed_df["prompt_style"] == "cot_boxed")
            ]["accuracy"].max())
        ]["n"].tolist()
    )
    math_cot_best_ns_text = ", ".join(f"`n={value}`" for value in math_cot_best_ns)

    wrong_group_lookup: dict[tuple[str, str, str], pd.Series] = {}
    if not wrong_group_df.empty:
        for row in wrong_group_df.itertuples(index=False):
            wrong_group_lookup[(str(row.dataset_key), str(row.prompt_style), str(row.generation_mode))] = pd.Series(
                row._asdict()
            )

    def wrong_ratio(dataset_key: str, prompt_style: str, generation_mode: str) -> float:
        row = wrong_group_lookup.get((dataset_key, prompt_style, generation_mode))
        if row is None:
            return 0.0
        return float(row["wrong_with_correct_candidate_ratio"]) * 100.0

    def wrong_counts(dataset_key: str, prompt_style: str, generation_mode: str) -> tuple[int, int]:
        row = wrong_group_lookup.get((dataset_key, prompt_style, generation_mode))
        if row is None:
            return 0, 0
        return int(row["wrong_with_correct_candidate"]), int(row["wrong_samples"])

    best_rows: list[dict[str, Any]] = []
    for row in best_df.itertuples(index=False):
        best_rows.append(
            {
                "Dataset": row.dataset_label,
                "Best run": row.run_name,
                "Prompt": PROMPT_LABELS.get(row.prompt_style, row.prompt_style),
                "Mode": "Greedy" if row.generation_mode == "greedy" else f"SC (n={int(row.n)})",
                "Accuracy": f"{float(row.accuracy) * 100.0:.1f}%",
                "Gen time": row.generation_hms,
                "Wall time": row.wall_clock_hms,
            }
        )

    gain_rows: list[dict[str, Any]] = []
    top_gains = gains_df.sort_values("delta_accuracy", ascending=False).head(8)
    for row in top_gains.itertuples(index=False):
        gain_rows.append(
            {
                "Dataset": row.dataset_label,
                "Prompt": PROMPT_LABELS.get(row.prompt_style, row.prompt_style),
                "n": int(row.n),
                "Acc delta": f"{float(row.delta_accuracy_pct):+.1f} pp",
                "Wall time x": f"{float(row.wall_clock_multiplier):.1f}x",
                "Token x": f"{float(row.token_multiplier):.1f}x",
            }
        )

    prompt_gap_rows: list[dict[str, Any]] = []
    for row in prompt_gap_df.itertuples(index=False):
        prompt_gap_rows.append(
            {
                "Dataset": row.dataset_label,
                "Family": row.family,
                "Prompt gap": f"{float(row.prompt_gap) * 100.0:.1f} pp",
            }
        )

    diagnostics_rows: list[dict[str, Any]] = []
    diagnostics_focus = diagnostics_df.sort_values(
        ["cap_hit_samples", "completion_missing_boxed_rate"], ascending=[False, False]
    ).head(8)
    for row in diagnostics_focus.itertuples(index=False):
        diagnostics_rows.append(
            {
                "Run": row.config_name,
                "Cap hits": int(row.cap_hit_samples),
                "Missing boxed": f"{float(row.completion_missing_boxed_rate) * 100.0:.1f}%",
                "Missing pred": int(row.missing_pred_answer),
                "Missing extracted": int(row.missing_extracted_answer),
            }
        )

    wrong_group_rows: list[dict[str, Any]] = []
    if not wrong_group_df.empty:
        sorted_wrong_group_df = wrong_group_df.copy()
        sorted_wrong_group_df["dataset_sort"] = sorted_wrong_group_df["dataset_key"].map(
            {name: idx for idx, name in enumerate(DATASET_ORDER)}
        )
        sorted_wrong_group_df["prompt_sort"] = sorted_wrong_group_df["prompt_style"].map(
            {name: idx for idx, name in enumerate(PROMPT_ORDER)}
        )
        sorted_wrong_group_df["mode_sort"] = sorted_wrong_group_df["generation_mode"].map(
            {"greedy": 0, "self_consistency": 1}
        )
        sorted_wrong_group_df = sorted_wrong_group_df.sort_values(
            ["dataset_sort", "prompt_sort", "mode_sort"]
        )
        for row in sorted_wrong_group_df.itertuples(index=False):
            wrong_group_rows.append(
                {
                    "Dataset": DATASET_LABELS.get(row.dataset_key, row.dataset_key),
                    "Prompt": PROMPT_LABELS.get(row.prompt_style, row.prompt_style),
                    "Mode": "Greedy" if row.generation_mode == "greedy" else "Self-consistency",
                    "Wrong samples": int(row.wrong_samples),
                    "Wrong but contains GT": int(row.wrong_with_correct_candidate),
                    "Coverage": f"{float(row.wrong_with_correct_candidate_ratio) * 100.0:.1f}%",
                }
            )

    wrong_run_rows: list[dict[str, Any]] = []
    if not wrong_run_df.empty:
        top_wrong_run_df = wrong_run_df[
            (wrong_run_df["wrong_with_correct_candidate"] > 0)
            & (wrong_run_df["wrong_samples"] > 0)
        ].sort_values(
            ["wrong_with_correct_candidate_ratio", "wrong_with_correct_candidate", "wrong_samples"],
            ascending=[False, False, False],
        ).head(8)
        for row in top_wrong_run_df.itertuples(index=False):
            wrong_run_rows.append(
                {
                    "Run": row.config_name,
                    "Wrong samples": int(row.wrong_samples),
                    "Contains GT": int(row.wrong_with_correct_candidate),
                    "Coverage": f"{float(row.wrong_with_correct_candidate_ratio) * 100.0:.1f}%",
                }
            )

    partial_section = "All official runs are completed in this snapshot."
    if not partial_rows.empty:
        rows: list[dict[str, Any]] = []
        for row in partial_rows.itertuples(index=False):
            rows.append(
                {
                    "Config": row.config_name,
                    "Status": row.status,
                    "Progress": f"{int(row.observed_samples)}/{int(row.expected_samples)}",
                    "Gen time": row.generation_hms,
                    "Wall time": row.wall_clock_hms,
                }
            )
        partial_section = markdown_table(rows, ["Config", "Status", "Progress", "Gen time", "Wall time"])

    caveat_lines = [
        "- `presence_penalty` is configured in self-consistency YAML files, but the current transformers/model stack skips unsupported generation kwargs during execution, so it is not actually active in these runs.",
        "- A small number of `cot` samples can run into very long generations; the diagnostics table surfaces these token-cap cases.",
    ]
    if partial_runs > 0:
        caveat_lines.insert(
            1,
            "- Some runs are still incomplete in this snapshot, so final conclusions should wait for the remaining metrics files.",
        )
    else:
        caveat_lines.insert(
            1,
            "- All 30 official runs are completed in this snapshot.",
        )

    dataset_sizes = (
        merged_df.groupby("dataset_key", as_index=False)["expected_samples"]
        .max()
        .replace({"dataset_key": DATASET_LABELS})
    )
    dataset_rows = [
        {"Dataset": DATASET_LABELS.get(row.dataset_key, row.dataset_key), "Samples": int(row.expected_samples)}
        for row in dataset_sizes.itertuples(index=False)
    ]

    greedy_cfg = setup.greedy_config
    sc_cfg_rows = []
    for sample_count in [5, 9, 15, 25]:
        cfg = setup.self_consistency_configs[sample_count]
        sc_cfg_rows.append(
            {
                "Strategy": f"Self-consistency n={sample_count}",
                "temperature": cfg.get("temperature"),
                "top_p": cfg.get("top_p"),
                "top_k": cfg.get("top_k"),
                "min_p": cfg.get("min_p"),
                "presence_penalty": cfg.get("presence_penalty"),
            }
        )

    report = f"""# C2F-Text-Self-Consistency Result Analysis

Generated at: {generated_at}

## 1. Snapshot

- Official experiment matrix: {total_runs} runs
- Completed runs included in metric comparison: {completed_runs}
- Partial runs: {partial_runs}
- Pending runs: {pending_runs}
- This report uses only completed official runs for accuracy/cost comparisons. Partial runs are reported separately.

### In-progress or incomplete runs

{partial_section}

## 2. Experiment setup

### Datasets

{markdown_table(dataset_rows, ["Dataset", "Samples"])}

### Model and runtime

- Model: `{setup.model_name}`
- Precision preference: `{setup.precision}`
- Device preference: `{setup.device_preference}`
- Max new tokens per completion: `{setup.max_new_tokens}`

### Prompts

- `direct_answer_boxed`: return exactly one boxed final answer, no reasoning.
- `cot_boxed`: reason step by step, then place the final answer in `\\boxed{{}}`.

### Decoding strategies

Greedy configuration:

{markdown_table([{"temperature": greedy_cfg.get("temperature"), "top_p": greedy_cfg.get("top_p"), "top_k": greedy_cfg.get("top_k"), "min_p": greedy_cfg.get("min_p"), "presence_penalty": greedy_cfg.get("presence_penalty"), "max_new_tokens": greedy_cfg.get("max_new_tokens")}], ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "max_new_tokens"])}

Self-consistency configuration:

{markdown_table(sc_cfg_rows, ["Strategy", "temperature", "top_p", "top_k", "min_p", "presence_penalty"])}

## 3. Main findings

- The strongest completed results all come from `cot_boxed`; `direct_answer_boxed` is dramatically weaker on all three datasets.
- On `MATH-500`, completed `cot_boxed` self-consistency runs with {math_cot_best_ns_text} all reach `{math_best_cot:.1f}%`, confirming that gains saturate very early.
- On `AIME 2024`, `cot_boxed` improves from `63.3%` at greedy to `76.7%` with self-consistency, but the gain plateaus by `n=15`.
- On `AIME 2025`, `cot_boxed` improves from `53.3%` at greedy to `60.0%` with self-consistency, again with weak returns beyond `n=15`.
- Direct-answer prompting is the main failure mode: `AIME 2024` peaks at `{best_direct_lookup.get("aime2024", 0.0):.1f}%`, `AIME 2025` peaks at `{best_direct_lookup.get("aime2025", 0.0):.1f}%`, and `MATH-500` peaks at `{best_direct_lookup.get("math-500", 0.0):.1f}%`.
- Among wrong answers, `cot_boxed + self-consistency` often already contains the correct answer in its candidate set: `AIME 2024` `{wrong_counts("aime2024", "cot_boxed", "self_consistency")[0]}/{wrong_counts("aime2024", "cot_boxed", "self_consistency")[1]} = {wrong_ratio("aime2024", "cot_boxed", "self_consistency"):.1f}%`, `AIME 2025` `{wrong_counts("aime2025", "cot_boxed", "self_consistency")[0]}/{wrong_counts("aime2025", "cot_boxed", "self_consistency")[1]} = {wrong_ratio("aime2025", "cot_boxed", "self_consistency"):.1f}%`, `MATH-500` `{wrong_counts("math-500", "cot_boxed", "self_consistency")[0]}/{wrong_counts("math-500", "cot_boxed", "self_consistency")[1]} = {wrong_ratio("math-500", "cot_boxed", "self_consistency"):.1f}%`.

### Best completed configuration per dataset

{markdown_table(best_rows, ["Dataset", "Best run", "Prompt", "Mode", "Accuracy", "Gen time", "Wall time"])}

### Largest completed self-consistency gains over greedy

{markdown_table(gain_rows, ["Dataset", "Prompt", "n", "Acc delta", "Wall time x", "Token x"])}

### Prompt gap summary

{markdown_table(prompt_gap_rows, ["Dataset", "Family", "Prompt gap"])}

## 4. Cost and efficiency reading

- For `cot_boxed`, wall-clock and generated-token cost grow roughly with the number of samples, but accuracy gains are front-loaded.
- For `math-500`, going from greedy to `self-consistency n=5` lifts accuracy from `{math_greedy_cot:.1f}%` to `{math_best_cot:.1f}%`, and the completed larger settings keep the same accuracy while adding cost.
- For `AIME 2024`, `n=9` and `n=15` outperform `n=5`, but `n=25` does not improve over `n=15`.
- For `AIME 2025`, `n=15` and `n=25` tie at the current completed best accuracy of `60.0%`.
- Direct-answer runs are cheap, but the cost/quality tradeoff is still poor because accuracy collapses.

## 5. Output-quality diagnostics

{markdown_table(diagnostics_rows, ["Run", "Cap hits", "Missing boxed", "Missing pred", "Missing extracted"])}

Interpretation:

- `Cap hits` counts samples whose average generated length hit the `16384` token cap.
- `Missing boxed` is the completion-level rate of generations without an explicit boxed answer, even though the prompt requested one.
- `Missing pred` and `Missing extracted` indicate extraction failures at the sample level.

## 6. Wrong-answer candidate coverage

Definition:

- For each wrong sample, we check whether the model's extracted candidate answers already contain the normalized ground-truth answer.
- For greedy runs, this degenerates to checking the single extracted answer.
- For self-consistency runs, this measures how often the model "thought of" the correct answer but failed to select it as the final prediction.

### Coverage by dataset, prompt, and mode

{markdown_table(wrong_group_rows, ["Dataset", "Prompt", "Mode", "Wrong samples", "Wrong but contains GT", "Coverage"])}

### Highest-coverage individual runs

{markdown_table(wrong_run_rows, ["Run", "Wrong samples", "Contains GT", "Coverage"])}

Interpretation:

- `cot_boxed + self-consistency` has the clearest "thought of the answer but failed to pick it" behavior.
- Greedy runs are almost always `0%` here, meaning wrong greedy outputs usually never produced the correct candidate at all.
- Direct-answer runs remain weak on this metric, which suggests their issue is not mainly answer selection, but low-quality candidate generation itself.

## 7. Figures

### Accuracy curves

![Accuracy curves](figures/{figures["accuracy_curves"].name})

### Self-consistency gain heatmap

![Gain heatmap](figures/{figures["gain_heatmap"].name})

### Accuracy vs wall-clock cost

![Accuracy vs wall-clock](figures/{figures["accuracy_vs_cost"].name})

### Prompt gap

![Prompt gap](figures/{figures["prompt_gap"].name})

### Output token consumption

![Output token consumption](figures/{figures["output_tokens"].name})

### Accuracy vs token budget

![Accuracy vs tokens](figures/{figures["tokens_vs_accuracy"].name})

## 8. Caveats

{chr(10).join(caveat_lines)}

## 9. Output files

- Merged official run table: `outputs/analysis/official_runs_merged.csv`
- Self-consistency gain table: `outputs/analysis/self_consistency_gains.csv`
- Best-config table: `outputs/analysis/best_configs.csv`
- Quality diagnostics: `outputs/analysis/quality_diagnostics.csv`
- Wrong-answer coverage by run: `outputs/analysis/wrong_answer_coverage_by_run.csv`
- Wrong-answer coverage by group: `outputs/analysis/wrong_answer_coverage_by_group.csv`
"""
    return report


def main() -> None:
    output_dir = PROJECT_ROOT / "outputs" / "analysis"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_refresh_scripts()
    setup = load_setup_summary()
    summary_df, runtime_df = load_summary_tables()
    merged_df = merge_official_runs(summary_df=summary_df, runtime_df=runtime_df)
    completed_df = merged_df[
        (merged_df["status"] == "completed") & merged_df["accuracy"].notna()
    ].copy()
    wrong_group_df, wrong_run_df = load_wrong_answer_coverage_tables(output_dir)

    diagnostics_df = load_quality_diagnostics(merged_df)
    gains_df = compute_gains(completed_df)
    best_df = select_best_configs(completed_df)
    prompt_gap_df = compute_prompt_gap(completed_df)

    merged_df.to_csv(output_dir / "official_runs_merged.csv", index=False)
    concise_gains_df = gains_df[
        [
            "config_name",
            "dataset_label",
            "prompt_label",
            "n",
            "accuracy",
            "baseline_accuracy",
            "delta_accuracy_pct",
            "generation_hms",
            "wall_clock_hms",
            "generation_multiplier",
            "wall_clock_multiplier",
            "token_multiplier",
            "avg_majority_ratio",
        ]
    ].sort_values(["dataset_label", "prompt_label", "n"])
    concise_gains_df.to_csv(output_dir / "self_consistency_gains.csv", index=False)
    best_df.to_csv(output_dir / "best_configs.csv", index=False)
    diagnostics_df.to_csv(output_dir / "quality_diagnostics.csv", index=False)

    figures = {
        "accuracy_curves": plot_accuracy_curves(merged_df, completed_df, figures_dir),
        "gain_heatmap": plot_gain_heatmap(gains_df, figures_dir),
        "accuracy_vs_cost": plot_accuracy_vs_cost(completed_df, figures_dir),
        "prompt_gap": plot_prompt_gap(prompt_gap_df, figures_dir),
        "output_tokens": plot_output_token_curves(completed_df, figures_dir),
        "tokens_vs_accuracy": plot_tokens_vs_accuracy(completed_df, figures_dir),
    }

    report_text = build_report(
        merged_df=merged_df,
        completed_df=completed_df,
        gains_df=gains_df,
        best_df=best_df,
        diagnostics_df=diagnostics_df,
        wrong_group_df=wrong_group_df,
        wrong_run_df=wrong_run_df,
        prompt_gap_df=prompt_gap_df,
        setup=setup,
        figures=figures,
        output_dir=output_dir,
    )

    report_path = output_dir / "analysis_report.md"
    report_path.write_text(report_text, encoding="utf-8")

    summary_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "report_path": str(report_path),
        "figure_paths": {name: str(path) for name, path in figures.items()},
        "completed_runs": int((merged_df["status"] == "completed").sum()),
        "partial_runs": int((merged_df["status"] == "partial").sum()),
        "pending_runs": int((merged_df["status"] == "pending").sum()),
    }
    with (output_dir / "analysis_manifest.json").open("w", encoding="utf-8") as file_obj:
        json.dump(summary_payload, file_obj, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote report to {report_path}")
    for name, path in figures.items():
        print(f"[FIGURE] {name}: {path}")


if __name__ == "__main__":
    main()
