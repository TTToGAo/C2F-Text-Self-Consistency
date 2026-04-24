"""Text-only generation engine using vLLM for Qwen-style causal language models."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

from src.answer_utils import postprocess_completion_for_prompt
from src.config_manager import ConfigManager

LOGGER = logging.getLogger(__name__)

# vLLM requires spawn multiprocessing when CUDA is touched before import.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


class TextvLLMEngine:
    """Run multi-sample text generation via vLLM for single-turn math prompts."""

    def __init__(self, config: ConfigManager) -> None:
        from vllm import LLM

        self.config = config
        self.model_name = str(config.require("model.name"))
        self.tokenizer_name = str(config.get("model.tokenizer_name", self.model_name))
        self.prompt_style = str(config.get("prompt.style", "")).strip()
        self.enable_thinking = bool(config.get("model.enable_thinking", False))

        cache_dir = str(config.get("model.cache_dir", "") or "").strip() or None
        trust_remote_code = bool(config.get("model.trust_remote_code", False))

        base_max_tokens = int(config.get("model.max_new_tokens", 32768))
        # If length retry is enabled, max_model_len must accommodate the
        # retried (multiplied) token budget so vLLM won't reject the request.
        effective_max_tokens = base_max_tokens
        if bool(config.get("model.length_retry_enabled", False)):
            multiplier = float(config.get("model.length_retry_max_tokens_multiplier", 2.0))
            effective_max_tokens = int(base_max_tokens * multiplier)
        # vLLM max_model_len covers prompt + generation; add headroom for prompt.
        prompt_headroom = int(config.get("model.vllm_prompt_headroom", 2048))
        max_model_len = effective_max_tokens + prompt_headroom

        gpu_util = float(config.get("model.vllm_gpu_memory_utilization", 0.92))
        enforce_eager = bool(config.get("model.vllm_enforce_eager", False))
        dtype = self._resolve_dtype_str(config.get("model.torch_dtype"))

        LOGGER.info(
            "Initializing vLLM engine: model=%s  max_model_len=%d  gpu_util=%.2f  dtype=%s",
            self.model_name, max_model_len, gpu_util, dtype,
        )

        self.llm = LLM(
            model=self.model_name,
            tokenizer=self.tokenizer_name,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_util,
            enforce_eager=enforce_eager,
            download_dir=cache_dir,
        )
        self.tokenizer = self.llm.get_tokenizer()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_dtype_str(configured: Any) -> str:
        name = str(configured or "").strip().lower()
        mapping = {
            "float32": "float32", "fp32": "float32",
            "float16": "float16", "fp16": "float16", "half": "float16",
            "bfloat16": "bfloat16", "bf16": "bfloat16",
        }
        return mapping.get(name, "auto")

    def _get_chat_template_kwargs(self) -> Dict[str, Any]:
        enable_thinking = self.config.get("model.enable_thinking", None)
        if enable_thinking is None:
            return {}
        return {"enable_thinking": bool(enable_thinking)}

    def _build_sampling_params(
        self,
        num_samples: int,
        max_tokens_override: Optional[int] = None,
    ) -> Any:
        from vllm import SamplingParams

        do_sample = bool(self.config.get("model.do_sample", True))
        if num_samples > 1 and not do_sample:
            LOGGER.warning(
                "model.do_sample=false is incompatible with self-consistency; forcing sampling."
            )
            do_sample = True

        temperature = float(self.config.get("model.temperature", 0.7)) if do_sample else 0.0
        top_p = float(self.config.get("model.top_p", 0.8)) if do_sample else 1.0
        top_k = int(self.config.get("model.top_k", 20)) if do_sample else -1

        max_tokens = max_tokens_override or int(self.config.get("model.max_new_tokens", 32768))

        return SamplingParams(
            n=int(num_samples),
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            min_tokens=int(self.config.get("model.min_new_tokens", 0)),
            repetition_penalty=float(self.config.get("model.repetition_penalty", 1.0)),
        )

    def _apply_chat_template(self, messages: Sequence[Dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **self._get_chat_template_kwargs(),
        )

    # ------------------------------------------------------------------
    # Result building
    # ------------------------------------------------------------------

    def _build_result(self, completions: List[Any], prompt_token_ids: Any) -> Dict[str, Any]:
        """Convert vLLM completions into the standard result dict."""
        answers: List[str] = []
        raw_answers: List[str] = []
        per_sample_tokens: List[int] = []
        finish_reasons: List[str] = []

        for completion in completions:
            text = completion.text.strip()
            raw_answers.append(text)
            per_sample_tokens.append(len(completion.token_ids))
            finish_reasons.append(getattr(completion, "finish_reason", None) or "unknown")

            if self.enable_thinking and "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            answers.append(text)

        processed_answers = [
            postprocess_completion_for_prompt(answer, prompt_style=self.prompt_style)
            for answer in answers
        ]

        total_tokens = sum(per_sample_tokens)
        avg_tokens = round(total_tokens / len(per_sample_tokens)) if per_sample_tokens else 0
        prompt_tokens = len(prompt_token_ids)
        length_limited_count = sum(1 for r in finish_reasons if r == "length")

        return {
            "answers": answers,
            "raw_answers": raw_answers,
            "processed_answers": processed_answers,
            "avg_text_tokens": avg_tokens,
            "total_text_tokens": total_tokens,
            "per_sample_text_tokens": per_sample_tokens,
            "prompt_tokens": prompt_tokens,
            "finish_reasons": finish_reasons,
            "length_limited_count": length_limited_count,
            "length_retry_applied": False,
            "length_retry_attempts": 0,
            "length_retry_max_tokens": None,
            "length_retry_recovered": 0,
        }

    # ------------------------------------------------------------------
    # Length-limited retry
    # ------------------------------------------------------------------

    def _is_length_retry_enabled(self) -> bool:
        return bool(self.config.get("model.length_retry_enabled", False))

    def _get_length_retry_multiplier(self) -> float:
        return float(self.config.get("model.length_retry_max_tokens_multiplier", 2.0))

    def _retry_length_limited(
        self,
        result: Dict[str, Any],
        prompt_text: str,
        num_samples: int,
    ) -> Dict[str, Any]:
        """Retry truncated samples with a higher max_tokens budget.

        Only samples whose ``finish_reason == "length"`` are re-generated.
        Non-truncated samples are kept as-is.
        """
        finish_reasons = result["finish_reasons"]
        truncated_indices = [i for i, r in enumerate(finish_reasons) if r == "length"]
        if not truncated_indices:
            return result

        multiplier = self._get_length_retry_multiplier()
        base_max = int(self.config.get("model.max_new_tokens", 32768))
        retry_max_tokens = int(base_max * multiplier)
        retry_n = len(truncated_indices)

        LOGGER.info(
            "Length retry: %d/%d samples hit max_tokens=%d; retrying with "
            "max_tokens=%d (x%.1f).",
            retry_n, num_samples, base_max, retry_max_tokens, multiplier,
        )

        retry_sampling = self._build_sampling_params(
            retry_n,
            max_tokens_override=retry_max_tokens,
        )

        try:
            retry_outputs = self.llm.generate(
                [prompt_text],
                retry_sampling,
                use_tqdm=False,
            )
        except Exception as exc:
            LOGGER.warning("Length retry generation failed: %s; keeping originals.", exc)
            result["length_retry_applied"] = True
            result["length_retry_attempts"] = 1
            result["length_retry_max_tokens"] = retry_max_tokens
            return result

        if not retry_outputs or not retry_outputs[0].outputs:
            LOGGER.warning("Length retry returned no outputs; keeping originals.")
            result["length_retry_applied"] = True
            result["length_retry_attempts"] = 1
            result["length_retry_max_tokens"] = retry_max_tokens
            return result

        # Splice retry results into original — replace only truncated samples.
        retry_completions = retry_outputs[0].outputs
        truncated_set = set(truncated_indices)
        recovered = 0
        retry_idx = 0

        for i in range(len(result["answers"])):
            if i not in truncated_set or retry_idx >= len(retry_completions):
                continue
            comp = retry_completions[retry_idx]
            retry_idx += 1

            text = comp.text.strip()
            new_reason = getattr(comp, "finish_reason", None) or "unknown"

            result["raw_answers"][i] = text
            if self.enable_thinking and "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            result["answers"][i] = text
            result["processed_answers"][i] = postprocess_completion_for_prompt(
                text, prompt_style=self.prompt_style,
            )
            result["per_sample_text_tokens"][i] = len(comp.token_ids)
            result["finish_reasons"][i] = new_reason
            if new_reason != "length":
                recovered += 1

        # Recompute aggregate token stats.
        total_tokens = sum(result["per_sample_text_tokens"])
        result["total_text_tokens"] = total_tokens
        result["avg_text_tokens"] = (
            round(total_tokens / len(result["per_sample_text_tokens"]))
            if result["per_sample_text_tokens"]
            else 0
        )
        result["length_limited_count"] = sum(
            1 for r in result["finish_reasons"] if r == "length"
        )
        result["length_retry_applied"] = True
        result["length_retry_attempts"] = 1
        result["length_retry_max_tokens"] = retry_max_tokens
        result["length_retry_recovered"] = recovered

        LOGGER.info(
            "Length retry done: recovered %d/%d truncated samples "
            "(remaining truncated: %d).",
            recovered, len(truncated_indices), result["length_limited_count"],
        )
        return result

    # ------------------------------------------------------------------
    # Public API (matches TextGenerationEngine interface)
    # ------------------------------------------------------------------

    def generate_samples(
        self,
        messages: Sequence[Dict[str, str]],
        num_samples: int,
    ) -> Dict[str, Any]:
        normalized_num_samples = int(num_samples)
        if normalized_num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {normalized_num_samples}.")

        prompt_text = self._apply_chat_template(messages)
        sampling_params = self._build_sampling_params(normalized_num_samples)

        request_outputs = self.llm.generate(
            [prompt_text],
            sampling_params,
            use_tqdm=False,
        )

        result = self._build_result(
            completions=request_outputs[0].outputs,
            prompt_token_ids=request_outputs[0].prompt_token_ids,
        )

        # Length-limited retry: re-generate truncated samples with 2x budget.
        if result["length_limited_count"] > 0 and self._is_length_retry_enabled():
            result = self._retry_length_limited(
                result=result,
                prompt_text=prompt_text,
                num_samples=normalized_num_samples,
            )

        return result
