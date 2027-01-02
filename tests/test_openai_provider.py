"""Tests for the OpenAI provider adapter."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_compare.providers import (
    LLMProvider,
    LLMResponse,
    ProviderError,
    openai_provider,
)
from llm_compare.providers.openai_provider import OpenAIProvider


def test_generate_normalizes_text_model_and_usage():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output_text="Generated text",
        usage=SimpleNamespace(input_tokens=12, output_tokens=34),
    )
    provider = OpenAIProvider(client=client)

    response = provider.generate("Test prompt", "explicit-model")

    assert isinstance(provider, LLMProvider)
    assert response == LLMResponse(
        provider="openai",
        model="explicit-model",
        text="Generated text",
        input_tokens=12,
        output_tokens=34,
    )
    client.responses.create.assert_called_once_with(
        model="explicit-model",
        input="Test prompt",
    )


def test_generate_returns_none_when_usage_is_missing():
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(output_text="Generated text")
    provider = OpenAIProvider(client=client)

    response = provider.generate("Test prompt", "explicit-model")

    assert response.input_tokens is None
    assert response.output_tokens is None


def test_init_fails_safely_when_api_key_is_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="OPENAI_API_KEY is required") as exc_info:
        OpenAIProvider()

    assert "sk-" not in str(exc_info.value)


def test_generate_translates_api_error(monkeypatch):
    class FakeAPIError(Exception):
        status_code = 429

    monkeypatch.setattr(openai_provider, "APIError", FakeAPIError)
    client = Mock()
    client.responses.create.side_effect = FakeAPIError("sensitive API key details")
    provider = OpenAIProvider(client=client)

    with pytest.raises(ProviderError, match="status code 429") as exc_info:
        provider.generate("Test prompt", "explicit-model")

    assert "sensitive API key details" not in str(exc_info.value)
