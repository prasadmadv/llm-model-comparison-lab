"""Tests for synchronous comparison execution."""

from unittest.mock import Mock

import pytest

from llm_compare import runner
from llm_compare.dataset import TestCase as DatasetTestCase
from llm_compare.pricing import ModelPricing
from llm_compare.providers import LLMResponse, ProviderError
from llm_compare.runner import ProviderTarget, run_comparison


def test_run_comparison_executes_every_pair_in_stable_order():
    first_provider = Mock()
    first_provider.generate.side_effect = [
        LLMResponse("first", "model-a", "A: first prompt"),
        LLMResponse("first", "model-a", "A: second prompt"),
    ]
    second_provider = Mock()
    second_provider.generate.side_effect = [
        LLMResponse("second", "model-b", "B: first prompt"),
        LLMResponse("second", "model-b", "B: second prompt"),
    ]
    test_cases = [
        DatasetTestCase(id="case-1", prompt="  First prompt.\n"),
        DatasetTestCase(id="case-2", prompt="Second prompt."),
    ]
    targets = [
        ProviderTarget(name="first", model="model-a", provider=first_provider),
        ProviderTarget(name="second", model="model-b", provider=second_provider),
    ]

    results = run_comparison(test_cases, targets)

    assert [(result.case_id, result.provider, result.model) for result in results] == [
        ("case-1", "first", "model-a"),
        ("case-1", "second", "model-b"),
        ("case-2", "first", "model-a"),
        ("case-2", "second", "model-b"),
    ]
    assert [result.prompt for result in results] == [
        "  First prompt.\n",
        "  First prompt.\n",
        "Second prompt.",
        "Second prompt.",
    ]
    assert [result.response.text for result in results if result.response] == [
        "A: first prompt",
        "B: first prompt",
        "A: second prompt",
        "B: second prompt",
    ]
    first_provider.generate.assert_has_calls(
        [
            (("  First prompt.\n", "model-a"),),
            (("Second prompt.", "model-a"),),
        ]
    )
    second_provider.generate.assert_has_calls(
        [
            (("  First prompt.\n", "model-b"),),
            (("Second prompt.", "model-b"),),
        ]
    )
    assert all(result.status == "success" for result in results)
    assert all(result.error is None for result in results)


def test_provider_error_records_failure_and_continues(monkeypatch):
    clock_values = iter([1.0, 1.25, 2.0, 2.5, 3.0, 3.75, 4.0, 5.0])
    monkeypatch.setattr(runner, "perf_counter", lambda: next(clock_values))
    first_provider = Mock()
    first_provider.generate.side_effect = [
        LLMResponse("first", "model-a", "First success"),
        LLMResponse("first", "model-a", "Second success"),
    ]
    second_provider = Mock()
    second_provider.generate.side_effect = [
        ProviderError("safe provider failure"),
        LLMResponse("second", "model-b", "Second target success"),
    ]
    test_cases = [
        DatasetTestCase(id="case-1", prompt="First prompt."),
        DatasetTestCase(id="case-2", prompt="Second prompt."),
    ]
    targets = [
        ProviderTarget(name="first", model="model-a", provider=first_provider),
        ProviderTarget(name="second", model="model-b", provider=second_provider),
    ]

    results = run_comparison(test_cases, targets)

    assert [result.status for result in results] == [
        "success",
        "error",
        "success",
        "success",
    ]
    assert results[1].error == "safe provider failure"
    assert results[1].response is None
    assert results[1].case_id == "case-1"
    assert results[1].provider == "second"
    assert results[1].model == "model-b"
    assert [result.elapsed_seconds for result in results] == [0.25, 0.5, 0.75, 1.0]
    assert first_provider.generate.call_count == 2
    assert second_provider.generate.call_count == 2


@pytest.mark.parametrize(
    ("test_cases", "targets"),
    [([], []), ([DatasetTestCase(id="case", prompt="Prompt.")], [])],
)
def test_run_comparison_returns_empty_when_no_pairs_exist(test_cases, targets):
    assert run_comparison(test_cases, targets) == []


def test_run_comparison_does_not_hide_unexpected_exceptions():
    provider = Mock()
    provider.generate.side_effect = RuntimeError("unexpected bug")
    target = ProviderTarget(name="broken", model="model", provider=provider)

    with pytest.raises(RuntimeError, match="unexpected bug"):
        run_comparison([DatasetTestCase(id="case", prompt="Prompt.")], [target])


def _run_single_result(response, pricing_config=None):
    provider = Mock()
    provider.generate.return_value = response
    target = ProviderTarget(name="openai", model="model-a", provider=provider)
    test_case = DatasetTestCase(id="case-1", prompt="Explain Python.")

    return run_comparison([test_case], [target], pricing_config)[0]


def _complete_pricing_config():
    return {
        "openai": {
            "model-a": ModelPricing(
                input_per_million=0.1,
                output_per_million=0.5,
            )
        }
    }


def test_run_comparison_estimates_costs_when_pricing_is_available():
    result = _run_single_result(
        LLMResponse(
            provider="openai",
            model="model-a",
            text="Python is a programming language",
            input_tokens=10_000,
            output_tokens=5_000,
        ),
        _complete_pricing_config(),
    )

    assert result.estimated_cost_usd == pytest.approx(0.0035)


def test_run_comparison_returns_none_cost_without_pricing_config():
    response = LLMResponse(
        provider="openai",
        model="model-a",
        text="Response text",
        input_tokens=10_000,
        output_tokens=5_000,
    )

    result = _run_single_result(response)

    assert result.estimated_cost_usd is None


@pytest.mark.parametrize(
    "pricing_config",
    [
        {"gemini": {"model-a": ModelPricing(0.1, 0.5)}},
        {"openai": {"another-model": ModelPricing(0.1, 0.5)}},
    ],
    ids=["missing-provider-pricing", "missing-model-pricing"],
)
def test_run_comparison_returns_none_cost_when_matching_pricing_is_missing(
    pricing_config,
):
    response = LLMResponse(
        provider="openai",
        model="model-a",
        text="Response text",
        input_tokens=10_000,
        output_tokens=5_000,
    )

    result = _run_single_result(response, pricing_config)

    assert result.estimated_cost_usd is None


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens"),
    [(None, 5_000), (10_000, None)],
    ids=["missing-input-usage", "missing-output-usage"],
)
def test_run_comparison_returns_none_cost_when_token_usage_is_missing(
    input_tokens,
    output_tokens,
):
    response = LLMResponse(
        provider="openai",
        model="model-a",
        text="Response text",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    result = _run_single_result(response, _complete_pricing_config())

    assert result.estimated_cost_usd is None


def test_run_comparison_returns_none_cost_after_provider_failure():
    provider = Mock()
    provider.generate.side_effect = ProviderError("safe provider failure")
    target = ProviderTarget(name="openai", model="model-a", provider=provider)
    test_case = DatasetTestCase(id="case-1", prompt="Explain Python.")

    result = run_comparison(
        [test_case],
        [target],
        _complete_pricing_config(),
    )[0]

    assert result.status == "error"
    assert result.estimated_cost_usd is None


@pytest.mark.parametrize(
    ("openai_fails", "gemini_fails", "expected_statuses"),
    [
        (False, True, ["success", "error"]),
        (True, False, ["error", "success"]),
        (True, True, ["error", "error"]),
    ],
    ids=["gemini-fails", "openai-fails", "both-fail"],
)
def test_run_comparison_preserves_mixed_provider_results(
    openai_fails, gemini_fails, expected_statuses
):
    openai_provider = Mock()
    gemini_provider = Mock()
    response = LLMResponse(
        provider="unused",
        model="unused",
        text="Generated response",
        input_tokens=10_000,
        output_tokens=5_000,
    )
    if openai_fails:
        openai_provider.generate.side_effect = ProviderError("OpenAI failed")
    else:
        openai_provider.generate.return_value = response
    if gemini_fails:
        gemini_provider.generate.side_effect = ProviderError("Gemini failed")
    else:
        gemini_provider.generate.return_value = response
    targets = [
        ProviderTarget(name="openai", model="openai-model", provider=openai_provider),
        ProviderTarget(name="gemini", model="gemini-model", provider=gemini_provider),
    ]
    pricing_config = {
        "openai": {
            "openai-model": ModelPricing(input_per_million=0.1, output_per_million=0.5)
        },
        "gemini": {
            "gemini-model": ModelPricing(input_per_million=0.1, output_per_million=0.5)
        },
    }

    results = run_comparison(
        [DatasetTestCase(id="case-1", prompt="Same prompt.")],
        targets,
        pricing_config,
    )

    assert [result.status for result in results] == expected_statuses
    assert [(result.provider, result.model) for result in results] == [
        ("openai", "openai-model"),
        ("gemini", "gemini-model"),
    ]
    for result in results:
        if result.status == "error":
            assert result.response is None
            assert result.error is not None
            assert result.estimated_cost_usd is None
        else:
            assert result.response == response
            assert result.error is None
            assert result.estimated_cost_usd == pytest.approx(0.0035)


def test_failed_case_does_not_stop_subsequent_cases():
    provider = Mock()
    provider.generate.side_effect = [
        ProviderError("first case failed"),
        LLMResponse("openai", "model-a", "second case succeeded"),
    ]
    target = ProviderTarget(name="openai", model="model-a", provider=provider)
    test_cases = [
        DatasetTestCase(id="case-1", prompt="First prompt."),
        DatasetTestCase(id="case-2", prompt="Second prompt."),
    ]

    results = run_comparison(test_cases, [target])

    assert [result.case_id for result in results] == ["case-1", "case-2"]
    assert [result.status for result in results] == ["error", "success"]
    assert results[0].estimated_cost_usd is None
    assert results[1].response.text == "second case succeeded"
