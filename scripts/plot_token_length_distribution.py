"""Plot the distribution of raw-completion output token lengths.

Walks active prediction files under outputs/{aime2024,aime2025,math-500}/,
re-tokenizes each raw_completions[i] with the matching model tokenizer,
and emits one data point per completion (so a n=5 question contributes 5
points, n=9 contributes 9, etc.).

For this analysis:
  * Instruct family is restricted to `cot_boxed` (direct_answer_boxed is
    excluded).
  * Thinking family additionally reports the token length up to (and
    including) the closing `</think>` tag, i.e. the length of the internal
    thinking block. The Qwen3-Thinking chat template emits the opening
    `<think>` tag in the prompt prefix, so the generated text only contains
    the closing tag.

Figures are produced under outputs/analysis_token_length/, one set per
dataset and one aggregate set:
  - token_length_hist_{dataset}.png              overlaid histograms
  - token_length_kde_{dataset}.png               KDE (log-x, overlay + split)
  - token_length_violin_{dataset}.png            violin/box by series
  - token_length_ccdf_{dataset}.png              CCDF on log-log scale
  - token_length_think_hist_{dataset}.png        Thinking raw vs think-only
  - token_length_summary.csv                     stats across all series
  - token_length_raw_v2.csv                      per-completion cache

Cache: outputs/analysis_token_length/token_length_raw_v2.csv is reloaded on
subsequent runs; pass --force to re-tokenize.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_ROOT = REPO_ROOT / "outputs"
DATASETS = ["aime2024", "aime2025", "math-500"]
ANALYSIS_DIR = OUTPUTS_ROOT / "analysis_token_length"
RAW_CACHE = ANALYSIS_DIR / "token_length_raw_v2.csv"

SKIP_SUFFIXES = ("_bak_old_params", "_bak_truncated")
SKIP_PREFIXES = ("smoke_", "math_500_greedy_direct_smoke", "math_500_sc_n5")

THINK_CLOSE = "</think>"

# Series keys used in plots. Each series is a (family, prompt_style, measure)
# triple where `measure` is either "raw" (full completion) or "think"
# (prefix up to and including </think>).
SERIES_COLORS = {
    ("Instruct", "cot_boxed", "raw"): "#1f77b4",
    ("Thinking", "thinking_boxed", "raw"): "#d62728",
    ("Thinking", "thinking_boxed", "think"): "#7f0e0e",
}

SERIES_LABEL = {
    ("Instruct", "cot_boxed", "raw"): "Instruct (cot)",
    ("Thinking", "thinking_boxed", "raw"): "Thinking (raw output)",
    ("Thinking", "thinking_boxed", "think"): "Thinking (</think> prefix)",
}


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def _is_active_run(run_dir: Path) -> bool:
    name = run_dir.name
    if any(name.endswith(suf) for suf in SKIP_SUFFIXES):
        return False
    if any(name.startswith(pre) for pre in SKIP_PREFIXES):
        return False
    if "smoke" in name:
        return False
    return (run_dir / "predictions.jsonl").exists()


def _model_family(model_name: str) -> str:
    lower = model_name.lower()
    if "thinking" in lower:
        return "Thinking"
    if "instruct" in lower:
        return "Instruct"
    return "Unknown"


def _iter_prediction_files() -> Iterable[Path]:
    for ds in DATASETS:
        ds_dir = OUTPUTS_ROOT / ds
        if not ds_dir.is_dir():
            continue
        for run_dir in sorted(ds_dir.iterdir()):
            if run_dir.is_dir() and _is_active_run(run_dir):
                yield run_dir / "predictions.jsonl"


def _load_tokenizers(model_paths: List[str]):
    from transformers import AutoTokenizer

    cache: Dict[str, object] = {}
    for path in model_paths:
        if path not in cache:
            cache[path] = AutoTokenizer.from_pretrained(
                path, trust_remote_code=False, local_files_only=True, use_fast=True,
            )
    return cache


def _count_tokens_batch(tokenizer, texts: List[str]) -> List[int]:
    if not texts:
        return []
    encoded = tokenizer(
        texts, add_special_tokens=False, padding=False, truncation=False,
        return_attention_mask=False, return_token_type_ids=False,
    )
    return [len(ids) for ids in encoded["input_ids"]]


def collect_per_completion(force: bool = False) -> pd.DataFrame:
    """Walk prediction files and return one row per completion."""
    if RAW_CACHE.exists() and not force:
        return pd.read_csv(RAW_CACHE)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

    rows_meta: List[Dict] = []
    # Two token buckets per model: full raw text, and think-prefix text.
    bucket_raw: Dict[str, List[str]] = {}
    bucket_raw_idx: Dict[str, List[int]] = {}
    bucket_think: Dict[str, List[str]] = {}
    bucket_think_idx: Dict[str, List[int]] = {}

    pred_files = list(_iter_prediction_files())
    print(f"Scanning {len(pred_files)} prediction files ...")

    for pred_path in pred_files:
        run_dir = pred_path.parent
        dataset = run_dir.parent.name
        with pred_path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                model_name = rec.get("model_name", "")
                family = _model_family(model_name)
                mode = rec.get("generation_mode", "")
                style = rec.get("prompt_style", "")
                n = int(rec.get("samples_collected", 0) or 0)
                raws = rec.get("raw_completions") or []
                for idx, text in enumerate(raws):
                    if not isinstance(text, str):
                        continue
                    row_idx = len(rows_meta)
                    meta = {
                        "dataset": dataset,
                        "run": run_dir.name,
                        "model_name": model_name,
                        "family": family,
                        "mode": mode,
                        "prompt_style": style,
                        "n_samples": n,
                        "task_id": rec.get("task_id"),
                        "completion_idx": idx,
                        "think_found": False,
                    }
                    rows_meta.append(meta)

                    bucket_raw.setdefault(model_name, []).append(text)
                    bucket_raw_idx.setdefault(model_name, []).append(row_idx)

                    if family == "Thinking":
                        close_idx = text.find(THINK_CLOSE)
                        if close_idx >= 0:
                            think_text = text[: close_idx + len(THINK_CLOSE)]
                            meta["think_found"] = True
                        else:
                            think_text = text
                        bucket_think.setdefault(model_name, []).append(think_text)
                        bucket_think_idx.setdefault(model_name, []).append(row_idx)

    total = len(rows_meta)
    print(f"Total completions to tokenize: {total}")
    if total == 0:
        return pd.DataFrame(rows_meta)

    tokenizers = _load_tokenizers(list(bucket_raw.keys()))

    raw_tokens = [0] * total
    think_tokens_arr: List[Optional[int]] = [None] * total
    BATCH = 64

    def _tokenize_into(bucket_texts, bucket_idxs, tokenizer, out_list, label):
        done = 0
        total_n = len(bucket_texts)
        print(f"  Tokenizing {total_n} {label} completions ...")
        for start in range(0, total_n, BATCH):
            chunk = bucket_texts[start : start + BATCH]
            lengths = _count_tokens_batch(tokenizer, chunk)
            for off, length in enumerate(lengths):
                out_list[bucket_idxs[start + off]] = int(length)
            done += len(chunk)
            if done % (BATCH * 40) == 0 or done == total_n:
                print(f"    progress: {done}/{total_n}")

    for model_name, texts in bucket_raw.items():
        _tokenize_into(texts, bucket_raw_idx[model_name], tokenizers[model_name],
                       raw_tokens, f"raw from {Path(model_name).name}")
    for model_name, texts in bucket_think.items():
        _tokenize_into(texts, bucket_think_idx[model_name], tokenizers[model_name],
                       think_tokens_arr, f"think-prefix from {Path(model_name).name}")

    for meta, raw_t, think_t in zip(rows_meta, raw_tokens, think_tokens_arr):
        meta["tokens_raw"] = int(raw_t)
        meta["tokens_think"] = int(think_t) if think_t is not None else -1

    df = pd.DataFrame(rows_meta)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CACHE, index=False)
    print(f"Cached per-completion rows to {RAW_CACHE}")
    return df


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def _filter_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Keep Instruct cot_boxed and Thinking thinking_boxed only."""
    keep = (
        ((df["family"] == "Instruct") & (df["prompt_style"] == "cot_boxed"))
        | ((df["family"] == "Thinking") & (df["prompt_style"] == "thinking_boxed"))
    )
    return df[keep].copy()


def _series_arrays(df: pd.DataFrame) -> List[Tuple[Tuple[str, str, str], np.ndarray]]:
    """Return ordered list of (series_key, values) pairs for plotting."""
    order = [
        ("Instruct", "cot_boxed", "raw"),
        ("Thinking", "thinking_boxed", "raw"),
        ("Thinking", "thinking_boxed", "think"),
    ]
    out = []
    for family, style, measure in order:
        sub = df[(df["family"] == family) & (df["prompt_style"] == style)]
        if sub.empty:
            continue
        if measure == "raw":
            vals = sub["tokens_raw"].to_numpy()
        else:
            vals = sub.loc[sub["tokens_think"] >= 0, "tokens_think"].to_numpy()
        if len(vals) == 0:
            continue
        out.append(((family, style, measure), vals))
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset in ["ALL"] + DATASETS:
        sub_ds = df if dataset == "ALL" else df[df["dataset"] == dataset]
        for (family, style, measure), vals in _series_arrays(sub_ds):
            rows.append({
                "dataset": dataset,
                "series": SERIES_LABEL[(family, style, measure)],
                "family": family,
                "prompt_style": style,
                "measure": measure,
                "count": len(vals),
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "p25": float(np.percentile(vals, 25)),
                "p75": float(np.percentile(vals, 75)),
                "p95": float(np.percentile(vals, 95)),
                "p99": float(np.percentile(vals, 99)),
                "max": int(vals.max()),
                "min": int(vals.min()),
                "std": float(vals.std()),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting primitives
# ---------------------------------------------------------------------------

def _annotate_stat_box(ax, series: List[Tuple[Tuple[str, str, str], np.ndarray]],
                       loc: str = "upper right") -> None:
    lines = []
    for key, arr in series:
        label = SERIES_LABEL[key]
        lines.append(
            f"{label}: n={len(arr)}  med={np.median(arr):.0f}  "
            f"mean={arr.mean():.0f}  p95={np.percentile(arr,95):.0f}"
        )
    if not lines:
        return
    text = "\n".join(lines)
    x, y, ha, va = (0.98, 0.98, "right", "top") if "right" in loc else (0.02, 0.98, "left", "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.9))


def plot_histogram(df: pd.DataFrame, out_path: Path, title_suffix: str) -> None:
    series = _series_arrays(df)
    if not series:
        return
    all_vals = np.concatenate([arr for _, arr in series])
    p99 = float(np.percentile(all_vals, 99))
    lin_cap = int(np.ceil(p99 / 1000.0) * 1000) or 1000
    lin_bins = np.linspace(0, lin_cap, 80)
    hi = max(all_vals.max(), 10)
    lo = max(all_vals.min(), 1)
    log_bins = np.logspace(np.log10(lo), np.log10(hi), 60)

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(14, 5))
    for key, arr in series:
        color = SERIES_COLORS[key]
        label = f"{SERIES_LABEL[key]} (n={len(arr)})"
        ax_lin.hist(np.clip(arr, 0, lin_cap), bins=lin_bins, alpha=0.5,
                    color=color, label=label, edgecolor="white", linewidth=0.3)
        ax_log.hist(arr, bins=log_bins, alpha=0.5, color=color, label=label,
                    edgecolor="white", linewidth=0.3)
        med = float(np.median(arr))
        ax_lin.axvline(med, color=color, linestyle="--", linewidth=1.2, alpha=0.9)
        ax_log.axvline(med, color=color, linestyle="--", linewidth=1.2, alpha=0.9)

    ax_lin.set_xlim(0, lin_cap)
    ax_lin.set_title(f"Linear (x clipped at p99 = {lin_cap:,})")
    ax_lin.set_xlabel("tokens per completion")
    ax_lin.set_ylabel("count")
    ax_lin.legend(loc="upper right", fontsize=8)
    ax_lin.grid(alpha=0.3)
    _annotate_stat_box(ax_lin, series, loc="upper left")

    ax_log.set_xscale("log")
    ax_log.set_title("Log-x (full range)")
    ax_log.set_xlabel("tokens per completion (log)")
    ax_log.set_ylabel("count")
    ax_log.legend(loc="upper left", fontsize=8)
    ax_log.grid(alpha=0.3, which="both")
    _annotate_stat_box(ax_log, series, loc="upper right")

    fig.suptitle(f"Raw-output token length per completion  |  {title_suffix}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_kde(df: pd.DataFrame, out_path: Path, title_suffix: str) -> None:
    try:
        from scipy.stats import gaussian_kde
    except ImportError:
        gaussian_kde = None

    series = _series_arrays(df)
    if not series:
        return
    all_vals = np.concatenate([arr for _, arr in series])
    lo = max(all_vals.min(), 1)
    hi = max(all_vals.max(), 10)
    xs = np.logspace(np.log10(lo), np.log10(hi), 1000)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for key, arr in series:
        color = SERIES_COLORS[key]
        label = f"{SERIES_LABEL[key]} (n={len(arr)})"
        log_arr = np.log10(np.clip(arr, 1, None))
        if gaussian_kde is not None and len(arr) > 1 and log_arr.std() > 0:
            kde = gaussian_kde(log_arr, bw_method=0.15)
            ys = kde(np.log10(xs))
            ys = ys / ys.max()
            ax.fill_between(xs, ys, alpha=0.25, color=color)
            ax.plot(xs, ys, color=color, linewidth=2, label=label)
        med = float(np.median(arr))
        ax.axvline(med, color=color, linestyle="--", linewidth=1.3, alpha=0.9)
        ax.annotate(f"{med:.0f}", xy=(med, 1.02), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="bottom",
                    color=color, fontsize=9)

    ax.set_xscale("log")
    ax.set_ylim(0, 1.2)
    ax.set_title(f"Peak-normalized KDE on log-x  |  {title_suffix}")
    ax.set_xlabel("tokens per completion (log)")
    ax.set_ylabel("density (normalized to peak)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    _annotate_stat_box(ax, series, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_violin(df: pd.DataFrame, out_path: Path, title_suffix: str) -> None:
    series = _series_arrays(df)
    if not series:
        return
    groups = [arr for _, arr in series]
    labels = [SERIES_LABEL[key] for key, _ in series]
    colors = [SERIES_COLORS[key] for key, _ in series]

    log_groups = [np.log10(np.clip(arr, 1, None)) for arr in groups]
    positions = np.arange(1, len(groups) + 1)
    fig, ax = plt.subplots(figsize=(max(8, 2.5 * len(groups) + 3), 6))
    parts = ax.violinplot(log_groups, positions=positions, showmeans=False,
                          showmedians=True, widths=0.8)
    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.45)
        pc.set_edgecolor("black")
    for key in ("cmins", "cmaxes", "cbars", "cmedians"):
        if key in parts:
            parts[key].set_color("black")
    bp = ax.boxplot(log_groups, positions=positions, widths=0.18,
                    showfliers=False, patch_artist=True)
    for box in bp["boxes"]:
        box.set(facecolor="white", alpha=0.8)

    for i, arr in enumerate(groups, start=1):
        med = float(np.median(arr))
        mean = float(arr.mean())
        p95 = float(np.percentile(arr, 95))
        log_med = float(np.log10(max(med, 1)))
        ax.annotate(f"med={med:.0f}\nmean={mean:.0f}\np95={p95:.0f}",
                    xy=(i, log_med), xytext=(18, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray",
                              alpha=0.9))

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    tick_exps = [0, 1, 2, 3, 4, 5]
    ax.set_yticks(tick_exps)
    ax.set_yticklabels([f"$10^{{{e}}}$" for e in tick_exps])
    ax.set_ylabel("tokens per completion (log)")
    ax.set_title(f"Per-completion token length by series  |  {title_suffix}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ccdf(df: pd.DataFrame, out_path: Path, title_suffix: str) -> None:
    series = _series_arrays(df)
    if not series:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    for key, arr in series:
        color = SERIES_COLORS[key]
        tokens = np.sort(arr)
        ccdf = 1.0 - np.arange(1, len(tokens) + 1) / len(tokens)
        ax.plot(tokens, ccdf, color=color, linewidth=2,
                label=f"{SERIES_LABEL[key]} (n={len(tokens)})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("tokens per completion (log)")
    ax.set_ylabel("P(length > x)")
    ax.set_title(f"Token length CCDF (tail view)  |  {title_suffix}")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_thinking_vs_think(df: pd.DataFrame, out_path: Path,
                           title_suffix: str) -> None:
    """Side-by-side raw vs </think>-prefix length for the Thinking family."""
    sub = df[(df["family"] == "Thinking") & (df["prompt_style"] == "thinking_boxed")]
    if sub.empty:
        return
    raw = sub["tokens_raw"].to_numpy()
    think = sub.loc[sub["tokens_think"] >= 0, "tokens_think"].to_numpy()
    after = sub.loc[sub["tokens_think"] >= 0]
    post_think = (after["tokens_raw"] - after["tokens_think"]).clip(lower=0).to_numpy()

    fig, (ax_hist, ax_frac) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram (log-x) comparing raw vs think-prefix vs post-think answer part
    hi = max(raw.max(), 10); lo = max(min(raw.min(), think.min() if len(think) else 1), 1)
    log_bins = np.logspace(np.log10(lo), np.log10(hi), 60)
    ax_hist.hist(raw, bins=log_bins, alpha=0.45, color="#d62728",
                 label=f"raw output (n={len(raw)})", edgecolor="white", linewidth=0.3)
    ax_hist.hist(think, bins=log_bins, alpha=0.45, color="#7f0e0e",
                 label=f"</think> prefix (n={len(think)})",
                 edgecolor="white", linewidth=0.3)
    ax_hist.hist(post_think, bins=log_bins, alpha=0.4, color="#f4a261",
                 label=f"answer after </think> (n={len(post_think)})",
                 edgecolor="white", linewidth=0.3)
    ax_hist.set_xscale("log")
    ax_hist.set_title("Thinking model: raw vs </think> prefix vs answer-only")
    ax_hist.set_xlabel("tokens (log)")
    ax_hist.set_ylabel("count")
    ax_hist.legend(loc="upper left", fontsize=8)
    ax_hist.grid(alpha=0.3, which="both")

    stats_lines = []
    for label, arr in [("raw", raw), ("</think> prefix", think),
                       ("answer after", post_think)]:
        stats_lines.append(
            f"{label}: med={np.median(arr):.0f}  mean={arr.mean():.0f}  "
            f"p95={np.percentile(arr,95):.0f}"
        )
    ax_hist.text(0.98, 0.98, "\n".join(stats_lines), transform=ax_hist.transAxes,
                 ha="right", va="top", fontsize=8,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    # Scatter of raw vs think with identity line
    if len(think) > 0:
        raw_for_think = after["tokens_raw"].to_numpy()
        ax_frac.scatter(raw_for_think, think, s=6, alpha=0.25, color="#d62728")
        lim_lo, lim_hi = max(1, min(raw_for_think.min(), think.min())), max(raw_for_think.max(), think.max())
        ax_frac.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="black",
                     linestyle="--", linewidth=1.0, label="y = x")
        ax_frac.set_xscale("log"); ax_frac.set_yscale("log")
        ax_frac.set_xlabel("raw output tokens (log)")
        ax_frac.set_ylabel("</think> prefix tokens (log)")
        ax_frac.set_title("Think-prefix vs raw length per completion")
        ax_frac.grid(alpha=0.3, which="both")
        frac = think / np.clip(raw_for_think, 1, None)
        ax_frac.text(0.02, 0.98,
                     f"median think/raw = {np.median(frac):.2%}\n"
                     f"mean   think/raw = {frac.mean():.2%}",
                     transform=ax_frac.transAxes, ha="left", va="top", fontsize=9,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))
        ax_frac.legend(loc="lower right")

    fig.suptitle(f"Thinking model — think content vs full raw output  |  {title_suffix}",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def render_for_df(df: pd.DataFrame, tag: str, title_suffix: str) -> None:
    if df.empty:
        return
    plot_histogram(df, ANALYSIS_DIR / f"token_length_hist_{tag}.png", title_suffix)
    plot_kde(df, ANALYSIS_DIR / f"token_length_kde_{tag}.png", title_suffix)
    plot_violin(df, ANALYSIS_DIR / f"token_length_violin_{tag}.png", title_suffix)
    plot_ccdf(df, ANALYSIS_DIR / f"token_length_ccdf_{tag}.png", title_suffix)
    plot_thinking_vs_think(df, ANALYSIS_DIR / f"token_length_think_hist_{tag}.png",
                           title_suffix)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Re-tokenize even if cache exists")
    args = parser.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = collect_per_completion(force=args.force)
    if raw_df.empty:
        print("No prediction data found.")
        return

    df = _filter_analysis(raw_df)
    print(f"Analysis rows after filtering: {len(df)} (Instruct cot_boxed + Thinking thinking_boxed)")

    summary = build_summary(df)
    summary_path = ANALYSIS_DIR / "token_length_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\nSummary:")
    print(summary.to_string(index=False))

    render_for_df(df, "all", "all datasets")
    for dataset in DATASETS:
        sub = df[df["dataset"] == dataset]
        if sub.empty:
            continue
        render_for_df(sub, dataset, dataset)

    print(f"\nFigures written to {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
