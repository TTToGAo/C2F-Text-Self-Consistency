"""Aggregate all run metrics into project-level summary CSV and JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.result_summary import collect_run_summaries, write_project_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment metrics into summary files.")
    parser.add_argument(
        "--outputs-root",
        default="outputs",
        help="Root outputs directory that contains per-run artifacts.",
    )
    parser.add_argument(
        "--summary-dir",
        default="outputs/summary",
        help="Directory where summary.csv and summary.json will be written.",
    )
    parser.add_argument(
        "--json-filename",
        default="summary.json",
        help="Summary JSON file name.",
    )
    parser.add_argument(
        "--csv-filename",
        default="summary.csv",
        help="Summary CSV file name.",
    )
    args = parser.parse_args()

    outputs_root = (PROJECT_ROOT / args.outputs_root).resolve()
    summary_dir = (PROJECT_ROOT / args.summary_dir).resolve()

    summary_records = collect_run_summaries(str(outputs_root))
    write_project_summary(
        summary_records=summary_records,
        summary_dir=str(summary_dir),
        json_filename=args.json_filename,
        csv_filename=args.csv_filename,
    )
    print(f"[DONE] Aggregated {len(summary_records)} runs into {summary_dir}")


if __name__ == "__main__":
    main()
