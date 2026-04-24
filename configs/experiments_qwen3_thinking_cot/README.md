This directory contains thinking-enabled text QA experiment configs for Qwen3-4B-Thinking-2507.

Matrix:
- Datasets: math_500, aime2024, aime2025
- Strategies: greedy, self-consistency n=5/9/15/25
- Prompt: thinking_boxed only

All configs inherit:
- ../default_config.yaml
- ../models/qwen3_4b_thinking_2507.yaml
- dataset-specific local dataset config
- ../prompts/thinking_boxed.yaml
- strategy-specific decoding config
