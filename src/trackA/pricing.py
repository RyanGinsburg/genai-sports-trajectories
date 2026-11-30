"""River prices used for estimates (USD per 1M tokens).

Source: https://console.river.ai/api/public/pricing (linked from
https://docs.river.ai/guides/inference-models/ as "Current token prices"), read 2026-11-29.
river.ai/pricing says "Preview rates, subject to change". Check the River Console
(Billing -> Pricing) before a real run.
"""

from __future__ import annotations

READ_ON = "2026-11-29"
SOURCE = "https://console.river.ai/api/public/pricing"
PRICES = {
    "Qwen/Qwen3.5-9B": {"train": 1.46, "sample_input": 0.66, "sample_cached": 0.132, "sample_output": 1.99},
}


def train_cost(tokens: int, model: str = "Qwen/Qwen3.5-9B") -> float:
    """All tokens of every example (prompt + completion) billed: conservative, since the docs
    do not say whether loss-masked prompt tokens are billed."""
    return tokens / 1e6 * PRICES[model]["train"]


def sample_cost(prompt_tokens: int, output_tokens: int, model: str = "Qwen/Qwen3.5-9B") -> float:
    p = PRICES[model]
    return prompt_tokens / 1e6 * p["sample_input"] + output_tokens / 1e6 * p["sample_output"]
