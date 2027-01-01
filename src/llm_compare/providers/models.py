"""Shared data models for LLM provider responses."""

from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Normalized response returned by an LLM provider."""

    provider: str
    model: str
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
