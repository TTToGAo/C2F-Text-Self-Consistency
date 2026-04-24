"""Analyze whether wrong predictions still contain the correct answer among candidates."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "summary" / "summary.csv"
RUNTIME_PATH = PROJECT_ROOT / "outputs" / "summary" / "runtime_summary.csv"
DATASET_ORDER = ["math-500", "aime2024", "aime2025"]
PROMPT_ORDER = ["cot_boxed", "direct_answer_boxed"]
N_ORDER = [1, 5, 9, 15, 25]
DATASET_LABELS = {
    "math-500": "MATH-500",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
}
PROMPT_LABELS = {
    "cot_boxed": "CoT + boxed",
    "direct_answer_boxed": "Direct answer + boxed",
}


def load_official_runs() -> pd.DataFrame:
    summary_df = pd.read_csv(SUMMARY_PATH)
    runtime_df = pd.read_csv(RUNTIME_PATH)
    runtime_df = runtime_df[~runtime_df["config_name"].str.contains("smoke", case=False, na=False)].copy()
    summary_df = summary_df[~summary_df["run_name"].str.contains("smoke", case=False, na=False)].copy()
    merged = runtime_df.merge(
        summary_df,
        on="run_name",
        how="left",
        suffixes=("_runtime", "_metrics"),
    )
    merged["dataset_key"] = merged["dataset_key_metrics"].combine_first(merged["dataset_key_runtime"])
    merged["prompt_style"] = merged["prompt_style_metrics"].combine_first(merged["prompt_style_runtime"])
    merged["generation_mode"] = merged["generation_mode_metrics"].combine_first(
        merged["generation_mode_runtime"]
    )
    merged["num_generation_samples"] = merged["num_generation_samples_metrics"].combine_first(
        merged["num_generation_samples_runtime"]
    )
    return merged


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
            is_correct = bool(record.get("is_correct", False))
            if is_correct:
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

    ratio = (
        wrong_with_correct_candidate / wrong_samples if wrong_samples > 0 else 0.0
    )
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


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.2, linewidth=0.8)


def plot_oracle_accuracy(detailed_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(len(DATASET_ORDER), len(PROMPT_ORDER), figsize=(12, 12), sharex=True)
    actual_color = "#1f77b4"
    oracle_color = "#d62728"

    for row_idx, dataset_key in enumerate(DATASET_ORDER):
        for col_idx, prompt_style in enumerate(PROMPT_ORDER):
            ax = axes[row_idx, col_idx]
            subset = detailed_df[
                (detailed_df["dataset_key"] == dataset_key)
                & (detailed_df["prompt_style"] == prompt_style)
            ].sort_values("num_generation_samples")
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
                for point in subset.itertuples(index=False):
                    ax.text(
                        int(point.num_generation_samples),
                        float(point.oracle_accuracy) * 100.0 + 0.8,
                        f"{float(point.oracle_accuracy) * 100.0:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=oracle_color,
                    )
            ax.set_title(f"{DATASET_LABELS[dataset_key]} | {PROMPT_LABELS[prompt_style]}")
            ax.set_ylim(0, 100)
            ax.set_xticks(N_ORDER)
            if col_idx == 0:
                ax.set_ylabel("Accuracy (%)")
            if row_idx == len(DATASET_ORDER) - 1:
                ax.set_xlabel("Number of samples")
            style_axes(ax)
            if row_idx == 0 and col_idx == 0:
                ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Actual accuracy vs oracle accuracy from candidate coverage", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    runs_df = load_official_runs()

    records: list[dict[str, Any]] = []
    for row in runs_df.itertuples(index=False):
        predictions_path = Path(str(getattr(row, "predictions_path", "") or ""))
        if not predictions_path.exists():
            continue
        analysis = analyze_predictions(predictions_path)
        records.append(
            {
                "config_name": row.config_name,
                "run_name": row.run_name,
                "dataset_key": row.dataset_key,
                "prompt_style": row.prompt_style,
                "generation_mode": row.generation_mode,
                "num_generation_samples": int(row.num_generation_samples),
                "accuracy": getattr(row, "accuracy_metrics", None),
                **analysis,
            }
        )

    detailed_df = pd.DataFrame.from_records(records)
    detailed_df = detailed_df.sort_values(
        ["dataset_key", "prompt_style", "generation_mode", "num_generation_samples"]
    ).reset_index(drop=True)
    detailed_df["oracle_correct_samples"] = (
        detailed_df["total_samples"] - detailed_df["wrong_without_correct_candidate"]
    )
    detailed_df["oracle_accuracy"] = (
        detailed_df["oracle_correct_samples"] / detailed_df["total_samples"]
    ).fillna(0.0)
    detailed_df["oracle_accuracy_gain"] = detailed_df["oracle_accuracy"] - detailed_df["accuracy"]

    aggregate_df = (
        detailed_df.groupby(["dataset_key", "prompt_style", "generation_mode"], as_index=False)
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

    detailed_path = ANALYSIS_DIR / "wrong_answer_coverage_by_run.csv"
    aggregate_path = ANALYSIS_DIR / "wrong_answer_coverage_by_group.csv"
    oracle_plot_path = ANALYSIS_DIR / "figures" / "oracle_accuracy_curves.png"
    oracle_plot_path.parent.mkdir(parents=True, exist_ok=True)
    detailed_df.to_csv(detailed_path, index=False)
    aggregate_df.to_csv(aggregate_path, index=False)
    plot_oracle_accuracy(detailed_df=detailed_df, output_path=oracle_plot_path)

    print(f"[DONE] Detailed per-run coverage: {detailed_path}")
    print(f"[DONE] Aggregate coverage: {aggregate_path}")
    print(f"[DONE] Oracle accuracy figure: {oracle_plot_path}")

    top_rows = detailed_df.sort_values(
        ["wrong_with_correct_candidate_ratio", "wrong_samples"], ascending=[False, False]
    ).head(10)
    if not top_rows.empty:
        print("[TOP] Runs with the highest wrong-sample correct-candidate ratio:")
        print(top_rows.to_string(index=False))


if __name__ == "__main__":
    main()
