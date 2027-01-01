"""Tests for the Gemini provider adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_compare.providers import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    gemini_provider,
)
from llm_compare.providers.gemini_provider import GeminiProvider


def test_generate_normalizes_text_model_and_usage():
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(
        text="Generated text",
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=34,
        ),
    )
    provider = GeminiProvider(client=client)

    response = provider.generate("Test prompt", "explicit-model")

    assert isinstance(provider, LLMProvider)
    assert response == LLMResponse(
        provider="gemini",
        model="explicit-model",
        text="Generated text",
        input_tokens=12,
        output_tokens=34,
    )
    client.models.generate_content.assert_called_once_with(
        model="explicit-model",
        contents="Test prompt",
    )


def test_generate_returns_none_when_usage_is_missing():
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(text="Generated text")
    provider = GeminiProvider(client=client)

    response = provider.generate("Test prompt", "explicit-model")

    assert response.input_tokens is None
    assert response.output_tokens is None


def test_init_fails_safely_when_api_key_is_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="GEMINI_API_KEY is required") as exc_info:
        GeminiProvider()

    assert "AIza" not in str(exc_info.value)


def test_generate_translates_api_error(monkeypatch):
    class FakeAPIError(Exception):
        pass

    monkeypatch.setattr(gemini_provider, "APIError", FakeAPIError)
    client = Mock()
    client.models.generate_content.side_effect = FakeAPIError("sensitive details")
    provider = GeminiProvider(client=client)

    with pytest.raises(ProviderError, match="The Gemini request failed") as exc_info:
        provider.generate("Test prompt", "explicit-model")

    assert "sensitive details" not in str(exc_info.value)
