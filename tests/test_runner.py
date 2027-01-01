"""Tests for synchronous comparison execution."""

from unittest.mock import Mock

import pytest

from llm_compare import runner
from llm_compare.dataset import TestCase as DatasetTestCase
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
