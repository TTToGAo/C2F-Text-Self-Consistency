"""Download and normalize local datasets for text-only experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as file_obj:
        loaded = yaml.safe_load(file_obj)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping config in {path}, got {type(loaded).__name__}.")
    return loaded


def _resolve_path(project_root: Path, value: str) -> Path:
    candidate = Path(str(value)).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (project_root / candidate).resolve()


def _first_present(row: Dict[str, Any], field_names: Iterable[str]) -> Any:
    for field_name in field_names:
        if field_name in row:
            value = row.get(field_name)
            if value not in (None, ""):
                return value
    return None


def _normalize_rows(
    dataset_key: str,
    rows: Iterable[Dict[str, Any]],
    spec: Dict[str, Any],
    source_label: str,
) -> List[Dict[str, Any]]:
    normalized_rows: List[Dict[str, Any]] = []
    question_fields = spec.get("question_fields", ["question"])
    answer_fields = spec.get("answer_fields", ["answer"])
    solution_fields = spec.get("solution_fields", ["solution"])
    task_id_fields = spec.get("task_id_fields", ["task_id", "id"])
    metadata_fields = spec.get("metadata_fields", [])

    for row_idx, row in enumerate(rows, start=1):
        question = _first_present(row, question_fields)
        answer = _first_present(row, answer_fields)
        if question in (None, "") or answer in (None, ""):
            continue

        raw_task_id = _first_present(row, task_id_fields)
        task_id = str(raw_task_id).strip() if raw_task_id not in (None, "") else ""
        if not task_id:
            task_id = f"{source_label}-{row_idx}"

        metadata = {
            field_name: row.get(field_name)
            for field_name in metadata_fields
            if field_name in row
        }
        metadata["source_label"] = source_label

        normalized_rows.append(
            {
                "task_id": task_id,
                "question": str(question).strip(),
                "answer": answer,
                "solution": _first_present(row, solution_fields),
                "dataset_key": dataset_key,
                "task_type": spec.get("task_type", "math_open"),
                "metadata": metadata,
            }
        )
    return normalized_rows


def _load_one_source(
    dataset_path: str,
    dataset_name: str | None,
    split: str,
    cache_dir: str | None,
) -> Any:
    from datasets import load_dataset

    dataset_kwargs: Dict[str, Any] = {"split": split}
    if cache_dir:
        dataset_kwargs["cache_dir"] = cache_dir
    if dataset_name:
        try:
            return load_dataset(dataset_path, name=dataset_name, **dataset_kwargs)
        except Exception:
            if str(dataset_name).strip().lower() != "default":
                raise
    return load_dataset(dataset_path, **dataset_kwargs)


def _download_file(url: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "C2F-Text-Self-Consistency/0.1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, target_path.open("wb") as file_obj:
        shutil.copyfileobj(response, file_obj)


def _load_local_dataset_file(file_path: Path, file_format: str) -> Any:
    from datasets import load_dataset

    normalized_format = str(file_format).strip().lower()
    if normalized_format in {"json", "jsonl"}:
        return load_dataset("json", data_files=str(file_path), split="train")
    if normalized_format == "parquet":
        return load_dataset("parquet", data_files=str(file_path), split="train")
    raise ValueError(f"Unsupported direct file format: {file_format}")


def _load_direct_sources(
    spec: Dict[str, Any],
    raw_dir: Path,
) -> List[tuple[str, Any]]:
    sources: List[tuple[str, Any]] = []
    downloads_dir = raw_dir / "downloads"
    for source_spec in spec.get("direct_files", []):
        source_label = str(source_spec["source_label"])
        url = str(source_spec["url"])
        file_format = str(source_spec.get("format", "json"))
        extension = "jsonl" if file_format in {"json", "jsonl"} else file_format
        file_name = str(source_spec.get("file_name", f"{source_label}.{extension}"))
        target_path = downloads_dir / file_name
        _download_file(url, target_path)
        dataset = _load_local_dataset_file(target_path, file_format)
        sources.append((source_label, dataset))
    return sources


def _load_dataset_sources(spec: Dict[str, Any], cache_dir: str | None) -> List[tuple[str, Any]]:
    if spec.get("direct_files"):
        raise ValueError(
            "_load_dataset_sources should not be called for direct_files-backed specs."
        )
    dataset_path = str(spec["dataset_path"])
    if "sources" in spec:
        sources = []
        for source_spec in spec["sources"]:
            dataset_name = source_spec.get("dataset_name")
            split = str(source_spec.get("split", spec.get("split", "train")))
            source_label = str(
                source_spec.get("source_label", dataset_name or split)
            )
            dataset = _load_one_source(dataset_path, dataset_name, split, cache_dir)
            sources.append((source_label, dataset))
        return sources

    dataset_name = spec.get("dataset_name")
    split = str(spec.get("split", "train"))
    source_label = str(dataset_name or split or "default")
    return [(source_label, _load_one_source(dataset_path, dataset_name, split, cache_dir))]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and normalize local datasets for C2F-Text-Self-Consistency."
    )
    parser.add_argument(
        "--config",
        default="configs/dataset_sources.yaml",
        help="Path to the dataset source config.",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        help="Dataset key to download, or 'all'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing processed JSONL and raw cache directories.",
    )
    parser.add_argument(
        "--skip-raw-save",
        action="store_true",
        help="Skip saving the raw Hugging Face dataset snapshot to disk.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config_path = _resolve_path(project_root, args.config)
    config = _load_yaml(str(config_path))
    defaults = config.get("defaults", {})
    datasets_config = config.get("datasets", {})
    if not isinstance(datasets_config, dict):
        raise ValueError("configs/dataset_sources.yaml must contain a 'datasets' mapping.")

    selected_keys = (
        sorted(datasets_config.keys())
        if args.dataset == "all"
        else [args.dataset]
    )
    cache_dir = defaults.get("cache_dir")
    resolved_cache_dir = str(_resolve_path(project_root, cache_dir)) if cache_dir else None

    for dataset_key in selected_keys:
        if dataset_key not in datasets_config:
            raise KeyError(f"Unknown dataset key: {dataset_key}")

        spec = dict(datasets_config[dataset_key])
        raw_dir = _resolve_path(project_root, spec["raw_dir"])
        processed_dir = _resolve_path(project_root, spec["processed_dir"])
        processed_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)

        processed_file = processed_dir / "test.jsonl"
        manifest_file = processed_dir / "manifest.json"

        if processed_file.exists() and not args.overwrite:
            print(f"[SKIP] {dataset_key}: {processed_file} already exists. Use --overwrite to rebuild.")
            continue

        source_datasets = (
            _load_direct_sources(spec, raw_dir)
            if spec.get("direct_files")
            else _load_dataset_sources(spec, resolved_cache_dir)
        )
        normalized_rows: List[Dict[str, Any]] = []
        for source_label, dataset in source_datasets:
            if (
                not spec.get("direct_files")
                and not args.skip_raw_save
                and bool(defaults.get("save_raw_dataset", True))
            ):
                target_raw_dir = raw_dir / source_label.lower().replace(" ", "_")
                if target_raw_dir.exists() and args.overwrite:
                    shutil.rmtree(target_raw_dir)
                if not target_raw_dir.exists():
                    dataset.save_to_disk(str(target_raw_dir))

            normalized_rows.extend(
                _normalize_rows(
                    dataset_key=dataset_key,
                    rows=dataset,
                    spec=spec,
                    source_label=source_label,
                )
            )

        normalized_rows = sorted(normalized_rows, key=lambda row: str(row["task_id"]))
        with processed_file.open("w", encoding="utf-8") as file_obj:
            for row in normalized_rows:
                file_obj.write(json.dumps(row, ensure_ascii=False) + "\n")

        manifest = {
            "dataset_key": dataset_key,
            "dataset_path": spec["dataset_path"],
            "num_rows": len(normalized_rows),
            "processed_file": str(processed_file),
            "raw_dir": str(raw_dir),
            "source_labels": [label for label, _ in source_datasets],
        }
        with manifest_file.open("w", encoding="utf-8") as file_obj:
            json.dump(manifest, file_obj, ensure_ascii=False, indent=2)

        print(f"[DONE] {dataset_key}: wrote {len(normalized_rows)} rows to {processed_file}")


if __name__ == "__main__":
    main()
