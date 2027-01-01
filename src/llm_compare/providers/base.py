"""Common interfaces for LLM providers."""

from typing import Protocol, runtime_checkable

from llm_compare.providers.models import LLMResponse


@runtime_checkable
class LLMProvider(Protocol):
    """Synchronous interface implemented by LLM provider adapters."""

    def generate(self, prompt: str, model: str) -> LLMResponse:
        """Generate a response for a prompt using the specified model."""
