"""Configuration loading helpers with YAML inheritance support."""

from __future__ import annotations

import copy
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import yaml


LOGGER = logging.getLogger(__name__)


class ConfigManager:
    """Load, query, render, and persist YAML experiment configurations."""

    def __init__(self, config_path: str) -> None:
        resolved_path = Path(config_path).expanduser().resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {resolved_path}")
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Configuration path is not a file: {resolved_path}")

        self.config_path = str(resolved_path)
        self.config_dir = str(resolved_path.parent)
        loaded_config = self._load_config_file(resolved_path, visited_paths=set())
        self.config: Dict[str, Any] = self._expand_env_vars(loaded_config)
        self._validate_common_sections()

    def _load_yaml_mapping(self, config_path: Path) -> Dict[str, Any]:
        try:
            with config_path.open("r", encoding="utf-8") as file_obj:
                loaded = yaml.safe_load(file_obj)
        except yaml.YAMLError as exc:
            raise RuntimeError(
                f"Failed to parse YAML configuration file '{config_path}': {exc}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Failed to read configuration file '{config_path}': {exc}"
            ) from exc

        if loaded is None:
            raise ValueError(f"Configuration file is empty: {config_path}")
        if not isinstance(loaded, dict):
            raise ValueError(
                "Configuration root must be a mapping/dictionary, "
                f"got {type(loaded).__name__}."
            )
        return loaded

    def _merge_dicts(
        self,
        base_config: Dict[str, Any],
        override_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        merged = copy.deepcopy(base_config)
        for key, override_value in override_config.items():
            base_value = merged.get(key)
            if isinstance(base_value, dict) and isinstance(override_value, dict):
                merged[key] = self._merge_dicts(base_value, override_value)
            else:
                merged[key] = copy.deepcopy(override_value)
        return merged

    def _load_config_file(
        self,
        config_path: Path,
        visited_paths: Set[Path],
    ) -> Dict[str, Any]:
        normalized_path = config_path.expanduser().resolve()
        if normalized_path in visited_paths:
            raise RuntimeError(
                f"Detected recursive config inheritance involving '{normalized_path}'."
            )

        visited_paths = set(visited_paths)
        visited_paths.add(normalized_path)
        current_config = self._load_yaml_mapping(normalized_path)

        raw_bases = current_config.pop("_base_", None)
        if raw_bases is None:
            return current_config

        if isinstance(raw_bases, (str, Path)):
            base_entries = [raw_bases]
        elif isinstance(raw_bases, list):
            base_entries = raw_bases
        else:
            raise ValueError(
                f"Unsupported _base_ value in '{normalized_path}': {raw_bases!r}"
            )

        merged_base: Dict[str, Any] = {}
        for base_entry in base_entries:
            base_path = Path(str(base_entry)).expanduser()
            if not base_path.is_absolute():
                base_path = (normalized_path.parent / base_path).resolve()
            base_config = self._load_config_file(base_path, visited_paths=visited_paths)
            merged_base = self._merge_dicts(merged_base, base_config)

        return self._merge_dicts(merged_base, current_config)

    def _expand_env_vars(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._expand_env_vars(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._expand_env_vars(item) for item in value]
        if isinstance(value, str):
            expanded = os.path.expandvars(value)
            if expanded.startswith("~"):
                return str(Path(expanded).expanduser())
            return expanded
        return value

    def _slugify(self, value: Any) -> str:
        text = str(value).strip().lower()
        text = text.replace(os.sep, "-").replace("/", "-")
        text = re.sub(r"[^a-z0-9._-]+", "-", text)
        text = re.sub(r"-{2,}", "-", text)
        text = text.strip("-.")
        return text or "na"

    def _flatten_for_template(
        self,
        value: Any,
        prefix: str,
        flattened: Dict[str, Any],
    ) -> None:
        if prefix:
            flattened[prefix] = value

        if isinstance(value, dict):
            for child_key, child_value in value.items():
                child_prefix = f"{prefix}.{child_key}" if prefix else str(child_key)
                self._flatten_for_template(child_value, child_prefix, flattened)
            return

        if isinstance(value, list):
            joined = "-".join(str(item) for item in value)
            if prefix:
                flattened[f"{prefix}.joined"] = joined
                flattened[f"{prefix}.slug"] = self._slugify(joined)
            for idx, child_value in enumerate(value):
                child_prefix = f"{prefix}.{idx}" if prefix else str(idx)
                self._flatten_for_template(child_value, child_prefix, flattened)
            return

        if prefix and isinstance(value, str):
            flattened[f"{prefix}.slug"] = self._slugify(value)
            basename = Path(value).name
            flattened[f"{prefix}.basename"] = basename
            flattened[f"{prefix}.basename.slug"] = self._slugify(basename)

    def _build_template_context(
        self,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        context: Dict[str, Any] = {}
        self._flatten_for_template(self.config, "", context)

        model_name = self.get("model.name", "")
        dataset_key = self.get("data.dataset_key", "")
        dataset_file = self.get("data.dataset_file", "")

        context["model.id"] = Path(str(model_name)).name or str(model_name)
        context["model.id.slug"] = self._slugify(context["model.id"])
        context["data.dataset_id"] = (
            str(dataset_key).strip() or Path(str(dataset_file)).stem or "dataset"
        )
        context["data.dataset_id.slug"] = self._slugify(context["data.dataset_id"])

        if extra_context:
            for key, value in extra_context.items():
                context[key] = value
                if isinstance(value, str):
                    context[f"{key}.slug"] = self._slugify(value)

        return context

    def _validate_common_sections(self) -> None:
        expected_sections = {
            "model",
            "generation",
            "prompt",
            "data",
            "experiment",
            "evaluation",
        }
        missing_sections = sorted(
            section for section in expected_sections if section not in self.config
        )
        if missing_sections:
            LOGGER.warning(
                "Configuration is missing common top-level sections: %s",
                missing_sections,
            )

    def _split_key(self, key: str) -> List[str]:
        if not isinstance(key, str):
            raise TypeError(f"Configuration key must be a string, got {type(key).__name__}.")
        normalized = key.strip()
        if not normalized:
            return []
        return [part.strip() for part in normalized.split(".") if part.strip()]

    def get(self, key: str, default: Any = None) -> Any:
        parts = self._split_key(key)
        if not parts:
            return default

        current: Any = self.config
        for part in parts:
            if isinstance(current, dict):
                if part not in current:
                    return default
                current = current[part]
                continue

            if isinstance(current, list):
                try:
                    index = int(part)
                except ValueError:
                    return default
                if index < 0 or index >= len(current):
                    return default
                current = current[index]
                continue

            return default

        return current

    def require(self, key: str) -> Any:
        sentinel = object()
        value = self.get(key, sentinel)
        if value is sentinel:
            raise KeyError(f"Required configuration key is missing: {key}")
        return value

    def set(self, key: str, value: Any) -> None:
        parts = self._split_key(key)
        if not parts:
            raise ValueError("Configuration key must not be empty.")

        current_node = self.config
        for part in parts[:-1]:
            next_node = current_node.get(part)
            if not isinstance(next_node, dict):
                next_node = {}
                current_node[part] = next_node
            current_node = next_node

        current_node[parts[-1]] = value

    def as_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.config)

    def resolve_path(self, key: str, default: Any = None) -> str:
        raw_value = self.get(key, default)
        if raw_value is None or str(raw_value).strip() == "":
            raise ValueError(f"Configuration path value is empty for key: {key}")

        candidate_path = Path(str(raw_value)).expanduser()
        if candidate_path.is_absolute():
            return str(candidate_path.resolve())
        return str((Path(self.config_dir) / candidate_path).resolve())

    def render_template(
        self,
        template: Any,
        extra_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        if template is None:
            return ""

        rendered = str(template)
        context = self._build_template_context(extra_context=extra_context)
        pattern = re.compile(r"\{([^{}]+)\}")

        def replace(match: re.Match[str]) -> str:
            key = match.group(1).strip()
            if key not in context:
                return match.group(0)
            return str(context[key])

        for _ in range(5):
            next_rendered = pattern.sub(replace, rendered)
            if next_rendered == rendered:
                break
            rendered = next_rendered
        return rendered

    def save(self, output_path: str) -> None:
        target_path = Path(output_path).expanduser()
        if not target_path.is_absolute():
            target_path = (Path(self.config_dir) / target_path).resolve()

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with target_path.open("w", encoding="utf-8") as file_obj:
            yaml.safe_dump(self.config, file_obj, allow_unicode=True, sort_keys=False)

