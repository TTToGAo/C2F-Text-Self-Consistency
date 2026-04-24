"""Text-only generation engine for Qwen-style causal language models."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config_manager import ConfigManager
from src.answer_utils import postprocess_completion_for_prompt


LOGGER = logging.getLogger(__name__)


class TextGenerationEngine:
    """Run multi-sample text generation for single-turn math prompts."""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config
        self.model_name = str(self.config.require("model.name"))
        self.tokenizer_name = str(self.config.get("model.tokenizer_name", self.model_name))
        self.cache_dir = self._optional_text(self.config.get("model.cache_dir", ""))
        self.trust_remote_code = bool(self.config.get("model.trust_remote_code", False))
        self.local_files_only = bool(self.config.get("model.local_files_only", True))
        self.prompt_style = str(self.config.get("prompt.style", "")).strip()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            cache_dir=self.cache_dir,
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map=self.config.get("model.device_map", "auto"),
            torch_dtype=self._resolve_torch_dtype(self.config.get("model.torch_dtype")),
            cache_dir=self.cache_dir,
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
        )
        self.model.eval()
        self.input_device = self._resolve_input_device()

    def _optional_text(self, value: Any) -> Optional[str]:
        text = str(value or "").strip()
        return text or None

    def _resolve_input_device(self) -> torch.device:
        for parameter in self.model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        return self.device

    def _resolve_torch_dtype(self, configured_dtype: Any) -> torch.dtype:
        dtype_name = str(configured_dtype or "").strip().lower()
        supported = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }

        if not dtype_name:
            return torch.bfloat16 if torch.cuda.is_available() else torch.float32
        resolved = supported.get(dtype_name)
        if resolved is None:
            LOGGER.warning(
                "Unsupported model.torch_dtype=%r; falling back to automatic default.",
                configured_dtype,
            )
            return torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    def _get_chat_template_kwargs(self) -> Dict[str, Any]:
        enable_thinking = self.config.get("model.enable_thinking", None)
        if enable_thinking is None:
            return {}
        return {"enable_thinking": bool(enable_thinking)}

    def _prepare_inputs(self, messages: Sequence[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        chat_text = self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **self._get_chat_template_kwargs(),
        )
        encoded = self.tokenizer(
            [chat_text],
            return_tensors="pt",
            padding=True,
        )
        return {key: value.to(self.input_device) for key, value in encoded.items()}

    def _attach_optional_generate_kwarg(
        self,
        generate_kwargs: Dict[str, Any],
        key: str,
        value: Any,
    ) -> None:
        if value is None:
            return
        generation_config = getattr(self.model, "generation_config", None)
        if generation_config is not None and hasattr(generation_config, key):
            generate_kwargs[key] = value
            return
        if not getattr(self, f"_warned_unsupported_{key}", False):
            LOGGER.warning(
                "Configured generation parameter '%s=%s' is not supported by the current "
                "transformers/model stack. Skipping it.",
                key,
                value,
            )
            setattr(self, f"_warned_unsupported_{key}", True)

    def _build_generate_kwargs(
        self,
        inputs: Dict[str, torch.Tensor],
        num_samples: int,
    ) -> Dict[str, Any]:
        do_sample = bool(self.config.get("model.do_sample", True))
        if num_samples > 1 and not do_sample:
            LOGGER.warning(
                "model.do_sample=false is incompatible with self-consistency; forcing sampling."
            )
            do_sample = True

        generate_kwargs: Dict[str, Any] = {
            **inputs,
            "num_return_sequences": int(num_samples),
            "do_sample": do_sample,
            "max_new_tokens": int(self.config.get("model.max_new_tokens", 16384)),
            "min_new_tokens": int(self.config.get("model.min_new_tokens", 0)),
            "repetition_penalty": float(self.config.get("model.repetition_penalty", 1.0)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        if do_sample:
            generate_kwargs["temperature"] = float(self.config.get("model.temperature", 0.7))
            generate_kwargs["top_p"] = float(self.config.get("model.top_p", 0.8))
            generate_kwargs["top_k"] = int(self.config.get("model.top_k", 20))
            self._attach_optional_generate_kwarg(
                generate_kwargs,
                "min_p",
                float(self.config.get("model.min_p", 0.0)),
            )

        self._attach_optional_generate_kwarg(
            generate_kwargs,
            "presence_penalty",
            float(self.config.get("model.presence_penalty", 0.0)),
        )
        return generate_kwargs

    def _decode_chunk(
        self,
        inputs: Dict[str, torch.Tensor],
        prompt_length: int,
        chunk_size: int,
    ) -> tuple:
        """Generate and decode a single chunk of samples. Returns (answers, raw_answers, processed_answers, token_counts)."""
        with torch.inference_mode():
            outputs = self.model.generate(
                **self._build_generate_kwargs(inputs=inputs, num_samples=chunk_size)
            )

        generated_token_ids = outputs[:, prompt_length:]
        answers = self.tokenizer.batch_decode(
            generated_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        answers = [answer.strip() for answer in answers]

        # Strip thinking content for thinking-enabled models.
        # <think> is a special token (already removed by skip_special_tokens),
        # but </think> is a regular token that remains in the decoded text.
        # Split on </think> and keep only the answer portion after it.
        # Preserve the full decoded text (including thinking) in raw_answers.
        raw_answers = list(answers)
        if self.config.get("model.enable_thinking", False):
            cleaned = []
            for ans in answers:
                if "</think>" in ans:
                    ans = ans.split("</think>", 1)[1].strip()
                cleaned.append(ans)
            answers = cleaned

        processed_answers = [
            postprocess_completion_for_prompt(answer, prompt_style=self.prompt_style)
            for answer in answers
        ]

        if self.tokenizer.pad_token_id is None:
            token_counts = torch.full(
                (generated_token_ids.shape[0],),
                int(generated_token_ids.shape[1]),
                dtype=torch.int64,
            )
        else:
            token_counts = generated_token_ids.ne(self.tokenizer.pad_token_id).sum(dim=1).to(torch.int64)

        # Free GPU memory from this chunk before starting the next one.
        del outputs, generated_token_ids
        torch.cuda.empty_cache()

        return answers, raw_answers, processed_answers, token_counts

    def generate_samples(
        self,
        messages: Sequence[Dict[str, str]],
        num_samples: int,
    ) -> Dict[str, Any]:
        normalized_num_samples = int(num_samples)
        if normalized_num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {normalized_num_samples}.")

        max_batch = int(self.config.get("model.generation_batch_size", 0))
        if max_batch <= 0:
            max_batch = normalized_num_samples

        inputs = self._prepare_inputs(messages)
        prompt_length = int(inputs["input_ids"].shape[-1])

        if normalized_num_samples <= max_batch:
            answers, raw_answers, processed_answers, token_counts = self._decode_chunk(
                inputs, prompt_length, normalized_num_samples,
            )
        else:
            all_answers: List[str] = []
            all_raw_answers: List[str] = []
            all_processed_answers: List[str] = []
            all_token_counts: List[torch.Tensor] = []

            remaining = normalized_num_samples
            chunk_idx = 0
            while remaining > 0:
                chunk = min(remaining, max_batch)
                LOGGER.info(
                    "Generating chunk %d: %d samples (%d/%d done)",
                    chunk_idx, chunk,
                    normalized_num_samples - remaining, normalized_num_samples,
                )
                a, ra, pa, tc = self._decode_chunk(inputs, prompt_length, chunk)
                all_answers.extend(a)
                all_raw_answers.extend(ra)
                all_processed_answers.extend(pa)
                all_token_counts.append(tc)
                remaining -= chunk
                chunk_idx += 1

            answers = all_answers
            raw_answers = all_raw_answers
            processed_answers = all_processed_answers
            token_counts = torch.cat(all_token_counts)

        return {
            "answers": answers,
            "raw_answers": raw_answers,
            "processed_answers": processed_answers,
            "avg_text_tokens": int(torch.round(token_counts.to(torch.float32).mean()).item())
            if token_counts.numel() > 0
            else 0,
            "total_text_tokens": int(token_counts.sum().item()),
            "per_sample_text_tokens": [int(item) for item in token_counts.tolist()],
            "prompt_tokens": int(inputs["input_ids"].ne(self.tokenizer.pad_token_id).sum().item())
            if self.tokenizer.pad_token_id is not None
            else int(inputs["input_ids"].numel()),
        }
