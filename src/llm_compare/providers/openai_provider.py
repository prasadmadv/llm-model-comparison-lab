"""OpenAI implementation of the shared LLM provider interface."""

import os

from openai import APIError, OpenAI

from llm_compare.providers.errors import ProviderError
from llm_compare.providers.models import LLMResponse


class OpenAIProvider:
    """Generate text with the OpenAI Responses API."""

    def __init__(self, client: OpenAI | None = None) -> None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if client is None and not api_key:
            raise ProviderError(
                "OPENAI_API_KEY is required to use the OpenAI provider."
            )

        self._client = client if client is not None else OpenAI(api_key=api_key)

    def generate(self, prompt: str, model: str) -> LLMResponse:
        """Generate a response and normalize its text and token usage."""
        try:
            response = self._client.responses.create(model=model, input=prompt)
        except APIError as exc:
            status_code = getattr(exc, "status_code", None)
            status = f" with status code {status_code}" if status_code else ""

            raise ProviderError(f"OpenAI API request failed{status}.") from None

        usage = getattr(response, "usage", None)
        return LLMResponse(
            provider="openai",
            model=model,
            text=response.output_text,
            input_tokens=usage.input_tokens if usage is not None else None,
            output_tokens=usage.output_tokens if usage is not None else None,
        )
