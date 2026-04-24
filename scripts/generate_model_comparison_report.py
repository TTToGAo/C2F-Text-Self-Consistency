"""Generate a unified comparison report for Qwen3-4B-Instruct-2507 vs Qwen3-4B-Thinking-2507."""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INSTRUCT_ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis"
THINKING_ANALYSIS_DIR = PROJECT_ROOT / "outputs" / "analysis_thinking"
DATASET_ORDER = ["math-500", "aime2024", "aime2025"]
N_ORDER = [1, 5, 9, 15, 25]
DATASET_LABELS = {
    "math-500": "MATH-500",
    "aime2024": "AIME 2024",
    "aime2025": "AIME 2025",
}
MODEL_ORDER = ["Instruct", "Thinking"]
MODEL_COLORS = {
    "Instruct": "#1f77b4",
    "Thinking": "#d62728",
}
MODEL_MARKERS = {
    "completed": "o",
    "partial": "D",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a side-by-side comparison report for Instruct vs Thinking runs."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/analysis_model_comparison",
        help="Directory where the comparison report and figures will be written.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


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


def load_run_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    instruct_df = read_csv(INSTRUCT_ANALYSIS_DIR / "official_runs_merged.csv")
    instruct_df = instruct_df[
        (instruct_df["prompt_style"] == "cot_boxed")
        & (instruct_df["model_name"].astype(str).str.contains("Instruct", case=False, na=False))
    ].copy()
    instruct_df["model_family"] = "Instruct"

    thinking_df = read_csv(THINKING_ANALYSIS_DIR / "official_runs_merged.csv")
    thinking_df["model_name"] = thinking_df["model_name"].fillna(
        "/data0/modelscope/models/Qwen3-4B-Thinking-2507"
    )
    thinking_df = thinking_df[
        thinking_df["prompt_style"].isin(["cot_boxed", "thinking_boxed"])
    ].copy()
    thinking_df["model_family"] = "Thinking"

    columns = [
        "config_name",
        "run_name",
        "status",
        "dataset_key",
        "generation_mode",
        "n",
        "accuracy",
        "accuracy_pct",
        "avg_text_tokens",
        "avg_text_tokens_k",
        "avg_latency_seconds",
        "avg_majority_ratio",
        "generation_seconds",
        "generation_hms",
        "wall_clock_seconds",
        "wall_clock_hms",
        "observed_samples",
        "expected_samples",
        "model_name",
        "model_family",
        "predictions_path",
    ]
    instruct_df = instruct_df[columns].copy()
    thinking_df = thinking_df[columns].copy()
    return instruct_df, thinking_df


def load_oracle_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    instruct_df = read_csv(INSTRUCT_ANALYSIS_DIR / "wrong_answer_coverage_by_run.csv")
    instruct_df = instruct_df[instruct_df["prompt_style"] == "cot_boxed"].copy()
    instruct_df["model_family"] = "Instruct"
    instruct_df["status"] = "completed"

    thinking_df = read_csv(THINKING_ANALYSIS_DIR / "wrong_answer_coverage_by_run.csv")
    thinking_df["model_family"] = "Thinking"
    return instruct_df, thinking_df


def build_comparison_tables(
    instruct_runs: pd.DataFrame,
    thinking_runs: pd.DataFrame,
    instruct_oracle: pd.DataFrame,
    thinking_oracle: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_df = pd.concat([instruct_runs, thinking_runs], ignore_index=True)
    long_df["dataset_label"] = long_df["dataset_key"].map(DATASET_LABELS).fillna(long_df["dataset_key"])
    long_df["mode_label"] = np.where(long_df["generation_mode"] == "greedy", "Greedy", "Self-Consistency")

    wide = instruct_runs.merge(
        thinking_runs,
        on=["dataset_key", "generation_mode", "n"],
        how="inner",
        suffixes=("_inst", "_think"),
    )
    wide["dataset_label"] = wide["dataset_key"].map(DATASET_LABELS).fillna(wide["dataset_key"])
    wide["accuracy_inst_pct"] = wide["accuracy_inst"] * 100.0
    wide["accuracy_think_pct"] = wide["accuracy_think"] * 100.0
    wide["delta_accuracy_pp"] = (wide["accuracy_think"] - wide["accuracy_inst"]) * 100.0
    wide["token_ratio"] = wide["avg_text_tokens_think"] / wide["avg_text_tokens_inst"]
    wide["latency_ratio"] = wide["avg_latency_seconds_think"] / wide["avg_latency_seconds_inst"]

    instruct_oracle = instruct_oracle[
        [
            "dataset_key",
            "generation_mode",
            "num_generation_samples",
            "oracle_accuracy",
            "wrong_with_correct_candidate_ratio",
        ]
    ].rename(
        columns={
            "num_generation_samples": "n",
            "oracle_accuracy": "oracle_accuracy_inst",
            "wrong_with_correct_candidate_ratio": "coverage_ratio_inst",
        }
    )
    thinking_oracle = thinking_oracle[
        [
            "dataset_key",
            "generation_mode",
            "num_generation_samples",
            "oracle_accuracy",
            "wrong_with_correct_candidate_ratio",
            "status",
        ]
    ].rename(
        columns={
            "num_generation_samples": "n",
            "oracle_accuracy": "oracle_accuracy_think",
            "wrong_with_correct_candidate_ratio": "coverage_ratio_think",
            "status": "oracle_status_think",
        }
    )
    wide = wide.merge(instruct_oracle, on=["dataset_key", "generation_mode", "n"], how="left")
    wide = wide.merge(thinking_oracle, on=["dataset_key", "generation_mode", "n"], how="left")
    wide["oracle_accuracy_inst_pct"] = wide["oracle_accuracy_inst"] * 100.0
    wide["oracle_accuracy_think_pct"] = wide["oracle_accuracy_think"] * 100.0
    wide["oracle_delta_pp"] = (wide["oracle_accuracy_think"] - wide["oracle_accuracy_inst"]) * 100.0
    wide["coverage_delta_pp"] = (wide["coverage_ratio_think"] - wide["coverage_ratio_inst"]) * 100.0
    wide = wide.sort_values(
        ["dataset_key", "n"],
        key=lambda s: s.map({name: idx for idx, name in enumerate(DATASET_ORDER)}) if s.name == "dataset_key" else s,
    ).reset_index(drop=True)

    return long_df, wide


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
    lo = max(0.0, 5.0 * (lo // 5))
    hi = min(100.0, 5.0 * ((hi + 4.99) // 5))
    if hi - lo < 10:
        lo = max(0.0, lo - 5)
        hi = min(100.0, hi + 5)
    return (lo, hi)


def _annotate_pair(ax, x_a, y_a, color_a, x_b, y_b, color_b, fontsize=8):
    """Annotate two series with smart positioning: higher value above, lower below.

    Uses offset-points so spacing is independent of y-axis range.
    When the two values are very close, adds horizontal displacement.
    """
    a_map = {int(x): float(y) for x, y in zip(x_a, y_a)}
    b_map = {int(x): float(y) for x, y in zip(x_b, y_b)}

    # Compute data-to-pixel ratio for the y axis to judge closeness
    ylim = ax.get_ylim()
    fig = ax.get_figure()
    bbox = ax.get_window_extent(fig.canvas.get_renderer())
    pts_per_unit = bbox.height / (ylim[1] - ylim[0]) if (ylim[1] - ylim[0]) else 1.0
    close_pts = 18  # if gap < 18 display-points, use horizontal stagger

    for x in sorted(set(a_map) | set(b_map)):
        va_val = a_map.get(x)
        vb_val = b_map.get(x)

        if va_val is not None and vb_val is not None:
            gap_pts = abs(va_val - vb_val) * pts_per_unit
            if va_val >= vb_val:
                hi_val, hi_c = va_val, color_a
                lo_val, lo_c = vb_val, color_b
            else:
                hi_val, hi_c = vb_val, color_b
                lo_val, lo_c = va_val, color_a
            if gap_pts < close_pts:
                ax.annotate(f"{hi_val:.1f}", (x, hi_val), textcoords="offset points",
                            xytext=(10, 5), ha="left", va="bottom", fontsize=fontsize, color=hi_c)
                ax.annotate(f"{lo_val:.1f}", (x, lo_val), textcoords="offset points",
                            xytext=(-10, -5), ha="right", va="top", fontsize=fontsize, color=lo_c)
            else:
                ax.annotate(f"{hi_val:.1f}", (x, hi_val), textcoords="offset points",
                            xytext=(0, 6), ha="center", va="bottom", fontsize=fontsize, color=hi_c)
                ax.annotate(f"{lo_val:.1f}", (x, lo_val), textcoords="offset points",
                            xytext=(0, -6), ha="center", va="top", fontsize=fontsize, color=lo_c)
        elif va_val is not None:
            ax.annotate(f"{va_val:.1f}", (x, va_val), textcoords="offset points",
                        xytext=(0, 6), ha="center", va="bottom", fontsize=fontsize, color=color_a)
        elif vb_val is not None:
            ax.annotate(f"{vb_val:.1f}", (x, vb_val), textcoords="offset points",
                        xytext=(0, 6), ha="center", va="bottom", fontsize=fontsize, color=color_b)


def plot_accuracy_curves(wide_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]

    # Pre-compute shared ylim so annotations can judge closeness
    all_acc = pd.concat([wide_df["accuracy_inst_pct"], wide_df["accuracy_think_pct"]])
    shared_ylim = _accuracy_ylim(all_acc)

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = wide_df[wide_df["dataset_key"] == dataset_key].sort_values("n")
        if subset.empty:
            continue

        inst_valid = subset.dropna(subset=["accuracy_inst_pct"])
        if not inst_valid.empty:
            ax.plot(
                inst_valid["n"].astype(int),
                inst_valid["accuracy_inst_pct"],
                color=MODEL_COLORS["Instruct"],
                marker="o",
                linewidth=2.2,
                label="Instruct",
            )
        think_valid = subset.dropna(subset=["accuracy_think_pct"])
        if not think_valid.empty:
            ax.plot(
                think_valid["n"].astype(int),
                think_valid["accuracy_think_pct"],
                color=MODEL_COLORS["Thinking"],
                marker="o",
                linewidth=2.2,
                label="Thinking",
            )

        for point in subset.itertuples(index=False):
            acc_val = getattr(point, "accuracy_think_pct", None)
            if acc_val is None or (isinstance(acc_val, float) and math.isnan(acc_val)):
                continue
            think_marker = "completed" if point.status_think == "completed" else "partial"
            ax.scatter(
                [int(point.n)],
                [float(acc_val)],
                color=MODEL_COLORS["Thinking"],
                marker=MODEL_MARKERS[think_marker],
                s=90,
                zorder=4,
            )
            if point.status_think != "completed":
                obs = getattr(point, "observed_samples_think", 0)
                exp = getattr(point, "expected_samples_think", 0)
                ax.annotate(
                    f"{float(acc_val):.1f}  ({int(obs)}/{int(exp)})",
                    (int(point.n), float(acc_val)),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=MODEL_COLORS["Thinking"],
                )

        # Collect completed-only thinking points for annotation (partial already labelled above)
        partial_n_set = set()
        for point in subset.itertuples(index=False):
            if getattr(point, "status_think", "completed") != "completed":
                partial_n_set.add(int(point.n))
        think_completed = think_valid[~think_valid["n"].astype(int).isin(partial_n_set)] if not think_valid.empty else think_valid

        ax.set_title(DATASET_LABELS[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        ax.set_ylim(*shared_ylim)
        style_axes(ax)

        # Annotate accuracy values — exclude partial-n from both series so
        # _annotate_pair doesn't collide with the progress label above
        inst_completed = inst_valid[~inst_valid["n"].astype(int).isin(partial_n_set)] if not inst_valid.empty else inst_valid
        inst_x = inst_completed["n"].astype(int).tolist() if not inst_completed.empty else []
        inst_y = inst_completed["accuracy_inst_pct"].tolist() if not inst_completed.empty else []
        think_x = think_completed["n"].astype(int).tolist() if not think_completed.empty else []
        think_y = think_completed["accuracy_think_pct"].tolist() if not think_completed.empty else []
        _annotate_pair(ax, think_x, think_y, MODEL_COLORS["Thinking"],
                       inst_x, inst_y, MODEL_COLORS["Instruct"], fontsize=8)
        # For partial-n x positions, annotate Instruct below the point to avoid progress label
        if not inst_valid.empty and partial_n_set:
            inst_at_partial = inst_valid[inst_valid["n"].astype(int).isin(partial_n_set)]
            for row in inst_at_partial.itertuples(index=False):
                ax.annotate(f"{float(row.accuracy_inst_pct):.1f}", (int(row.n), float(row.accuracy_inst_pct)),
                            textcoords="offset points", xytext=(0, -6),
                            ha="center", va="top", fontsize=8, color=MODEL_COLORS["Instruct"])

    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Thinking vs Instruct: accuracy on shared CoT experiments", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "accuracy_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _heatmap_matrix(
    wide_df: pd.DataFrame,
    value_col: str,
    status_col: str = "status_think",
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.full((len(DATASET_ORDER), len(N_ORDER)), np.nan)
    partial = np.zeros((len(DATASET_ORDER), len(N_ORDER)), dtype=bool)
    for row_idx, dataset_key in enumerate(DATASET_ORDER):
        subset = wide_df[wide_df["dataset_key"] == dataset_key]
        for col_idx, n in enumerate(N_ORDER):
            match = subset[subset["n"] == n]
            if not match.empty:
                matrix[row_idx, col_idx] = float(match.iloc[0][value_col])
                partial[row_idx, col_idx] = str(match.iloc[0][status_col]) != "completed"
    return matrix, partial


def plot_delta_heatmap(wide_df: pd.DataFrame, figures_dir: Path) -> Path:
    matrix, partial = _heatmap_matrix(wide_df, "delta_accuracy_pp")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cmap = matplotlib.colormaps["RdYlGn"].copy()
    cmap.set_bad("#e6e6e6")
    finite_values = matrix[np.isfinite(matrix)]
    vmin = float(np.min(finite_values)) if finite_values.size else -1.0
    vmax = float(np.max(finite_values)) if finite_values.size else 1.0
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(N_ORDER)))
    ax.set_xticklabels([f"n={n}" for n in N_ORDER])
    ax.set_yticks(range(len(DATASET_ORDER)))
    ax.set_yticklabels([DATASET_LABELS[item] for item in DATASET_ORDER])
    ax.set_title("Thinking - Instruct accuracy delta (percentage points)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                label = "NA"
            else:
                label = f"{value:+.1f}"
                if partial[i, j]:
                    label += " P"
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Accuracy delta (pp)")
    fig.tight_layout()
    output_path = figures_dir / "accuracy_delta_heatmap.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_token_curves(wide_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = wide_df[wide_df["dataset_key"] == dataset_key].sort_values("n")
        inst_valid = subset.dropna(subset=["avg_text_tokens_inst"])
        inst_valid = inst_valid[inst_valid["avg_text_tokens_inst"] > 0]
        if not inst_valid.empty:
            ax.plot(
                inst_valid["n"].astype(int),
                inst_valid["avg_text_tokens_inst"],
                color=MODEL_COLORS["Instruct"],
                marker="o",
                linewidth=2.2,
                label="Instruct",
            )
        think_valid = subset.dropna(subset=["avg_text_tokens_think"])
        think_valid = think_valid[think_valid["avg_text_tokens_think"] > 0]
        if not think_valid.empty:
            ax.plot(
                think_valid["n"].astype(int),
                think_valid["avg_text_tokens_think"],
                color=MODEL_COLORS["Thinking"],
                marker="o",
                linewidth=2.2,
                label="Thinking",
            )
        for point in subset.itertuples(index=False):
            tok_val = getattr(point, "avg_text_tokens_think", None)
            if getattr(point, "status_think", "completed") != "completed" and tok_val and tok_val > 0:
                ax.scatter(
                    [int(point.n)],
                    [float(tok_val)],
                    color=MODEL_COLORS["Thinking"],
                    marker="D",
                    s=90,
                    zorder=4,
                )
        ax.set_title(DATASET_LABELS[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        if inst_valid["avg_text_tokens_inst"].any() or (not think_valid.empty and think_valid["avg_text_tokens_think"].any()):
            ax.set_yscale("log")
        style_axes(ax)

    axes[0].set_ylabel("Average generated output tokens per sample (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Thinking vs Instruct: output token consumption", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "output_tokens_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_latency_curves(wide_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = wide_df[wide_df["dataset_key"] == dataset_key].sort_values("n")
        inst_valid = subset.dropna(subset=["avg_latency_seconds_inst"])
        if not inst_valid.empty:
            ax.plot(
                inst_valid["n"].astype(int),
                inst_valid["avg_latency_seconds_inst"],
                color=MODEL_COLORS["Instruct"],
                marker="o",
                linewidth=2.2,
                label="Instruct",
            )
        think_valid = subset.dropna(subset=["avg_latency_seconds_think"])
        if not think_valid.empty:
            ax.plot(
                think_valid["n"].astype(int),
                think_valid["avg_latency_seconds_think"],
                color=MODEL_COLORS["Thinking"],
                marker="o",
                linewidth=2.2,
                label="Thinking",
            )
        for point in subset.itertuples(index=False):
            lat_val = getattr(point, "avg_latency_seconds_think", None)
            if getattr(point, "status_think", "completed") != "completed" and lat_val and not (isinstance(lat_val, float) and math.isnan(lat_val)):
                ax.scatter(
                    [int(point.n)],
                    [float(lat_val)],
                    color=MODEL_COLORS["Thinking"],
                    marker="D",
                    s=90,
                    zorder=4,
                )
        ax.set_title(DATASET_LABELS[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        style_axes(ax)

    axes[0].set_ylabel("Average latency per sample (seconds)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Thinking vs Instruct: per-sample latency", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "avg_latency_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_oracle_curves(wide_df: pd.DataFrame, figures_dir: Path) -> Path:
    fig, axes = plt.subplots(1, len(DATASET_ORDER), figsize=(15, 4.8), sharex=True, sharey=True)
    if len(DATASET_ORDER) == 1:
        axes = [axes]

    all_oracle = pd.concat([
        wide_df["oracle_accuracy_inst_pct"],
        wide_df["oracle_accuracy_think_pct"],
        wide_df["accuracy_inst_pct"],
        wide_df["accuracy_think_pct"],
    ])
    shared_ylim = _accuracy_ylim(all_oracle)

    for idx, dataset_key in enumerate(DATASET_ORDER):
        ax = axes[idx]
        subset = wide_df[wide_df["dataset_key"] == dataset_key].sort_values("n")
        inst_valid = subset.dropna(subset=["oracle_accuracy_inst_pct"])
        if not inst_valid.empty:
            ax.plot(
                inst_valid["n"].astype(int),
                inst_valid["oracle_accuracy_inst_pct"],
                color=MODEL_COLORS["Instruct"],
                marker="o",
                linewidth=2.2,
                label="Instruct oracle",
            )
        think_valid = subset.dropna(subset=["oracle_accuracy_think_pct"])
        if not think_valid.empty:
            ax.plot(
                think_valid["n"].astype(int),
                think_valid["oracle_accuracy_think_pct"],
                color=MODEL_COLORS["Thinking"],
                marker="o",
                linewidth=2.2,
                label="Thinking oracle",
            )
        for point in subset.itertuples(index=False):
            oracle_val = getattr(point, "oracle_accuracy_think_pct", None)
            if getattr(point, "status_think", "completed") != "completed" and oracle_val and not (isinstance(oracle_val, float) and math.isnan(oracle_val)):
                ax.scatter(
                    [int(point.n)],
                    [float(oracle_val)],
                    color=MODEL_COLORS["Thinking"],
                    marker="D",
                    s=90,
                    zorder=4,
                )
        ax.set_title(DATASET_LABELS[dataset_key])
        ax.set_xticks(N_ORDER)
        ax.set_xlabel("n")
        ax.set_ylim(*shared_ylim)
        style_axes(ax)

        # Annotate oracle values
        inst_x = inst_valid["n"].astype(int).tolist() if not inst_valid.empty else []
        inst_y = inst_valid["oracle_accuracy_inst_pct"].tolist() if not inst_valid.empty else []
        think_x = think_valid["n"].astype(int).tolist() if not think_valid.empty else []
        think_y = think_valid["oracle_accuracy_think_pct"].tolist() if not think_valid.empty else []
        _annotate_pair(ax, think_x, think_y, MODEL_COLORS["Thinking"],
                       inst_x, inst_y, MODEL_COLORS["Instruct"], fontsize=8)

    axes[0].set_ylabel("Oracle accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Thinking vs Instruct: oracle accuracy from candidate coverage", y=1.08)
    fig.tight_layout()
    output_path = figures_dir / "oracle_accuracy_curves.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_report(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    figures: dict[str, Path],
    output_dir: Path,
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    instruct_completed = int((long_df["model_family"] == "Instruct").sum())
    thinking_completed = int(
        ((long_df["model_family"] == "Thinking") & (long_df["status"] == "completed")).sum()
    )
    thinking_partial = int(
        ((long_df["model_family"] == "Thinking") & (long_df["status"] != "completed")).sum()
    )

    completed_common = wide_df[wide_df["status_think"] == "completed"].copy()
    partial_common = wide_df[wide_df["status_think"] != "completed"].copy()
    think_better = int((completed_common["delta_accuracy_pp"] > 0).sum())
    inst_better = int((completed_common["delta_accuracy_pp"] < 0).sum())
    ties = int((completed_common["delta_accuracy_pp"].abs() < 1e-9).sum())

    dataset_avg = (
        completed_common.groupby("dataset_key", as_index=False)
        .agg(
            avg_delta_accuracy_pp=("delta_accuracy_pp", "mean"),
            avg_token_ratio=("token_ratio", "mean"),
            avg_latency_ratio=("latency_ratio", "mean"),
            avg_oracle_delta_pp=("oracle_delta_pp", "mean"),
        )
        .sort_values("dataset_key", key=lambda s: s.map({name: idx for idx, name in enumerate(DATASET_ORDER)}))
    )

    dataset_summary_lines = []
    for row in dataset_avg.itertuples(index=False):
        ds = DATASET_LABELS[row.dataset_key]
        delta = float(row.avg_delta_accuracy_pp)
        who = "Thinking" if delta > 0 else "Instruct"
        dataset_summary_lines.append(
            f"  - `{ds}`：`{who}` 平均高 `{abs(delta):.2f}` 个点，"
            f"Thinking token 开销约 `{float(row.avg_token_ratio):.2f}x`，"
            f"时延约 `{float(row.avg_latency_ratio):.2f}x`"
        )
    dataset_summary_bullets = "- 从平均值看：\n" + "\n".join(dataset_summary_lines)

    dataset_rows = []
    for row in dataset_avg.itertuples(index=False):
        dataset_rows.append(
            {
                "数据集": DATASET_LABELS[row.dataset_key],
                "Thinking - Instruct 准确率差": f"{float(row.avg_delta_accuracy_pp):+.2f} pp",
                "Thinking / Instruct token": f"{float(row.avg_token_ratio):.2f}x",
                "Thinking / Instruct 时延": f"{float(row.avg_latency_ratio):.2f}x",
                "Thinking - Instruct Oracle 差": f"{float(row.avg_oracle_delta_pp):+.2f} pp",
            }
        )

    partial_rows = []
    for row in partial_common.itertuples(index=False):
        partial_rows.append(
            {
                "数据集": DATASET_LABELS[row.dataset_key],
                "n": int(row.n),
                "Instruct": f"{float(row.accuracy_inst_pct):.2f}%",
                "Thinking(阶段)": f"{float(row.accuracy_think_pct):.2f}%",
                "差值": f"{float(row.delta_accuracy_pp):+.2f} pp",
                "Thinking 进度": f"{int(row.observed_samples_think)}/{int(row.expected_samples_think)}",
            }
        )

    best_rows = []
    for model_family in MODEL_ORDER:
        model_subset = long_df[
            (long_df["model_family"] == model_family)
            & ((long_df["status"] == "completed") | (model_family == "Thinking"))
        ].copy()
        sortable = model_subset.sort_values(
            ["dataset_key", "accuracy", "status", "n"],
            ascending=[True, False, True, True],
        )
        best = sortable.groupby("dataset_key", as_index=False).head(1)
        for row in best.itertuples(index=False):
            best_rows.append(
                {
                    "模型": model_family,
                    "数据集": DATASET_LABELS[row.dataset_key],
                    "最佳 n": int(row.n),
                    "状态": row.status,
                    "准确率": f"{float(row.accuracy) * 100.0:.2f}%",
                    "平均输出 token": f"{float(row.avg_text_tokens):,.1f}",
                    "平均时延(s)": f"{float(row.avg_latency_seconds):.2f}",
                }
            )

    compare_rows = []
    for row in wide_df.itertuples(index=False):
        compare_rows.append(
            {
                "数据集": DATASET_LABELS[row.dataset_key],
                "模式": "Greedy" if row.generation_mode == "greedy" else "SC",
                "n": int(row.n),
                "Instruct 准确率": f"{float(row.accuracy_inst_pct):.2f}%",
                "Thinking 准确率": f"{float(row.accuracy_think_pct):.2f}%",
                "差值": f"{float(row.delta_accuracy_pp):+.2f} pp",
                "Thinking 状态": row.status_think,
                "Thinking 进度": f"{int(row.observed_samples_think)}/{int(row.expected_samples_think)}",
                "token 倍数": f"{float(row.token_ratio):.2f}x",
                "时延倍数": f"{float(row.latency_ratio):.2f}x",
                "Oracle 差值": f"{float(row.oracle_delta_pp):+.2f} pp",
            }
        )

    report = f"""# Qwen3-4B-Thinking-2507 vs Qwen3-4B-Instruct-2507 对比报告

生成时间：{generated_at}

## 1. 对比范围

- 这份报告比较两边**共同存在**的实验空间：Instruct 使用 `cot_boxed` prompt，Thinking 使用 `thinking_boxed` prompt。
- 不包含 `direct_answer_boxed`，因为 `Thinking` 这轮没有跑 direct-answer 分支。
- `Instruct` 共同配置共 `{instruct_completed}` 条，当前已全部完成。
- `Thinking` 共同配置共 `{len(wide_df)}` 条，当前 `{thinking_completed}` 条完成，`{thinking_partial}` 条仍在跑。

## 2. 总结结论

- 在已完成的 `{len(completed_common)}` 个共同配置上，`Thinking` 更优 `{think_better}` 次，`Instruct` 更优 `{inst_better}` 次，打平 `{ties}` 次。
{dataset_summary_bullets}

## 3. 数据集级别汇总

{markdown_table(dataset_rows, ["数据集", "Thinking - Instruct 准确率差", "Thinking / Instruct token", "Thinking / Instruct 时延", "Thinking - Instruct Oracle 差"])}

## 4. 尚未完成的共同配置

{markdown_table(partial_rows, ["数据集", "n", "Instruct", "Thinking(阶段)", "差值", "Thinking 进度"])}

解读：当前仍有 `{len(partial_common)}` 条 Thinking 实验尚未完成。

## 5. 两边各自最优配置

{markdown_table(best_rows, ["模型", "数据集", "最佳 n", "状态", "准确率", "平均输出 token", "平均时延(s)"])}

## 6. 逐配置对比总表

{markdown_table(compare_rows, ["数据集", "模式", "n", "Instruct 准确率", "Thinking 准确率", "差值", "Thinking 状态", "Thinking 进度", "token 倍数", "时延倍数", "Oracle 差值"])}

## 7. 图表

### 同一张准确率曲线图

![准确率曲线](figures/{figures["accuracy_curves"].name})

### Thinking - Instruct 准确率差热力图

![准确率差热力图](figures/{figures["accuracy_delta"].name})

### 同一张输出 token 消耗图

![输出 token 对比](figures/{figures["output_tokens"].name})

### 同一张平均时延图

![平均时延对比](figures/{figures["avg_latency"].name})

### 同一张 Oracle 准确率图

![Oracle 准确率对比](figures/{figures["oracle_accuracy"].name})

## 8. 读图建议

- 如果你最关心“精度”，先看准确率曲线和准确率差热力图。
- 如果你最关心“成本”，再看输出 token 和平均时延两张图。
- 如果你最关心“还有没有后处理挖潜空间”，看 Oracle 准确率图和总表里的 `Oracle 差值`。

## 9. 输出文件

- 长表：`{output_dir / "comparison_runs_long.csv"}`
- 宽表：`{output_dir / "comparison_runs_wide.csv"}`
- 最优配置表：`{output_dir / "best_by_model.csv"}`
- 图表目录：`{output_dir / "figures"}`
"""
    return report


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    instruct_runs, thinking_runs = load_run_tables()
    instruct_oracle, thinking_oracle = load_oracle_tables()
    long_df, wide_df = build_comparison_tables(
        instruct_runs=instruct_runs,
        thinking_runs=thinking_runs,
        instruct_oracle=instruct_oracle,
        thinking_oracle=thinking_oracle,
    )

    long_df.to_csv(output_dir / "comparison_runs_long.csv", index=False)
    wide_df.to_csv(output_dir / "comparison_runs_wide.csv", index=False)

    best_rows = []
    for model_family in MODEL_ORDER:
        model_subset = long_df[long_df["model_family"] == model_family].copy()
        sortable = model_subset.sort_values(
            ["dataset_key", "accuracy", "status", "n"],
            ascending=[True, False, True, True],
        )
        best = sortable.groupby("dataset_key", as_index=False).head(1)
        best_rows.append(best)
    best_df = pd.concat(best_rows, ignore_index=True)
    best_df.to_csv(output_dir / "best_by_model.csv", index=False)

    figures = {
        "accuracy_curves": plot_accuracy_curves(wide_df, figures_dir),
        "accuracy_delta": plot_delta_heatmap(wide_df, figures_dir),
        "output_tokens": plot_token_curves(wide_df, figures_dir),
        "avg_latency": plot_latency_curves(wide_df, figures_dir),
        "oracle_accuracy": plot_oracle_curves(wide_df, figures_dir),
    }

    report_text = build_report(
        long_df=long_df,
        wide_df=wide_df,
        figures=figures,
        output_dir=output_dir,
    )
    report_path = output_dir / "analysis_report_zh.md"
    report_path.write_text(report_text, encoding="utf-8")

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "report_path": str(report_path),
        "figure_paths": {name: str(path) for name, path in figures.items()},
        "completed_common_rows": int((wide_df["status_think"] == "completed").sum()),
        "partial_common_rows": int((wide_df["status_think"] != "completed").sum()),
    }
    with (output_dir / "analysis_manifest.json").open("w", encoding="utf-8") as file_obj:
        json.dump(manifest, file_obj, ensure_ascii=False, indent=2)

    print(f"[DONE] Wrote report to {report_path}")
    for name, path in figures.items():
        print(f"[FIGURE] {name}: {path}")


if __name__ == "__main__":
    main()
