"""Google Gemini implementation of the shared LLM provider interface."""

import os

from google import genai
from google.genai.errors import APIError

from llm_compare.providers.errors import ProviderError
from llm_compare.providers.models import LLMResponse


class GeminiProvider:
    """Generate text with the Google Gen AI SDK."""

    def __init__(self, client: genai.Client | None = None) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if client is None and not api_key:
            raise ProviderError(
                "GEMINI_API_KEY is required to use the Gemini provider."
            )

        self._client = client if client is not None else genai.Client(api_key=api_key)

    def generate(self, prompt: str, model: str) -> LLMResponse:
        """Generate a response and normalize its text and token usage."""
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=prompt,
            )
        except APIError as exc:
            status_code = getattr(exc, "code", None) or getattr(
                exc, "status_code", None
            )
            status = f" with status code {status_code}" if status_code else ""
            raise ProviderError(f"Gemini API request failed{status}.") from None

        usage = getattr(response, "usage_metadata", None)
        return LLMResponse(
            provider="gemini",
            model=model,
            text=response.text or "",
            input_tokens=(
                getattr(usage, "prompt_token_count", None)
                if usage is not None
                else None
            ),
            output_tokens=(
                getattr(usage, "candidates_token_count", None)
                if usage is not None
                else None
            ),
        )
