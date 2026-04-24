"""Prompt construction helpers for text-only experiments."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from src.config_manager import ConfigManager


DEFAULT_USER_TEMPLATES = {
    "direct_answer_boxed": (
        "Solve the following math problem.\n\n"
        "{question}\n\n"
        "Return only the final answer.\n"
        "Do not show any reasoning, derivation, or explanation.\n"
        "Preserve any units or symbols required by the problem statement.\n"
        "Your entire response must be exactly one \\boxed{{}} expression."
    ),
    "cot_boxed": (
        "Solve the following math problem.\n\n"
        "{question}\n\n"
        "Please reason step by step, and put your final answer in \\boxed{{}}."
    ),
    "multiple_choice_json": (
        "{question}\n\n"
        "Please show your reasoning briefly if needed, and then answer with a JSON object "
        'whose answer field contains only the option letter, for example {"answer": "C"}.'
    ),
}


class PromptBuilder:
    """Build chat messages from config templates and normalized samples."""

    def __init__(self, config: ConfigManager) -> None:
        self.config = config
        self.prompt_style = str(self.config.get("prompt.style", "direct_answer_boxed")).strip()
        self.system_prompt = str(self.config.get("prompt.system_prompt", "")).strip()
        configured_template = str(self.config.get("prompt.user_template", "")).strip()
        self.user_template = configured_template or DEFAULT_USER_TEMPLATES.get(
            self.prompt_style,
            DEFAULT_USER_TEMPLATES["direct_answer_boxed"],
        )

    def build_messages(self, sample: Dict[str, Any]) -> Tuple[List[Dict[str, str]], str]:
        question = str(sample.get("question", "")).strip()
        if not question:
            raise ValueError("Sample is missing a non-empty question.")

        user_prompt = self.user_template.format(
            question=question,
            task_id=sample.get("task_id", ""),
            dataset_key=sample.get("dataset_key", ""),
        )

        messages: List[Dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return messages, user_prompt
