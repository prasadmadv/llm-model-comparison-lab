"""Tests for shared provider interfaces and response models."""

from llm_compare.providers import LLMProvider, LLMResponse


def test_response_model_allows_missing_token_usage():
    response = LLMResponse(
        provider="openai",
        model="example-model",
        text="Generated text",
    )

    assert response.provider == "openai"
    assert response.model == "example-model"
    assert response.text == "Generated text"
    assert response.input_tokens is None
    assert response.output_tokens is None


def test_response_model_accepts_token_usage():
    response = LLMResponse(
        provider="gemini",
        model="example-model",
        text="Generated text",
        input_tokens=12,
        output_tokens=34,
    )

    assert response.input_tokens == 12
    assert response.output_tokens == 34


def test_provider_implementation_satisfies_protocol():
    class StubProvider:
        def generate(self, prompt: str, model: str) -> LLMResponse:
            return LLMResponse(
                provider="stub",
                model=model,
                text=prompt,
            )

    provider = StubProvider()

    assert isinstance(provider, LLMProvider)
    assert provider.generate("hello", "example-model").text == "hello"
