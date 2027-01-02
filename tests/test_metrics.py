import pytest

from llm_compare.metrics import calculate_cost
from llm_compare.pricing import ModelPricing


def test_calculate_cost_returns_correct_total():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10_000
    output_tokens = 5_000
    result = calculate_cost(input_tokens, output_tokens, pricing)
    assert result == pytest.approx(0.0035)


def test_calculate_cost_returns_zero_when_token_counts_are_zero():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 0
    output_tokens = 0
    result = calculate_cost(input_tokens, output_tokens, pricing)
    assert result == 0.0


def test_calculate_cost_returns_none_when_missing_input_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = None
    output_tokens = 5_000
    result = calculate_cost(input_tokens, output_tokens, pricing)
    assert result is None


def test_calculate_cost_returns_none_when_missing_output_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10_000
    output_tokens = None
    result = calculate_cost(input_tokens, output_tokens, pricing)
    assert result is None


def test_calculate_cost_returns_none_when_missing_pricing():
    pricing = None
    input_tokens = 10_000
    output_tokens = 5_000
    result = calculate_cost(input_tokens, output_tokens, pricing)
    assert result is None


def test_calculate_cost_returns_error_when_negative_input_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = -10_000
    output_tokens = 5_000
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be non-negative." in str(excinfo.value)


def test_calculate_cost_returns_error_when_negative_output_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10_000
    output_tokens = -5_000
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be non-negative." in str(excinfo.value)


def test_calculate_cost_returns_error_when_non_integer_input_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10.5
    output_tokens = 5_000
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be integers." in str(excinfo.value)


def test_calculate_cost_returns_error_when_non_integer_output_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10_000
    output_tokens = 5.5
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be integers." in str(excinfo.value)


def test_calculate_cost_returns_error_when_boolean_input_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = True
    output_tokens = 5_000
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be integers." in str(excinfo.value)


def test_calculate_cost_returns_error_when_boolean_output_tokens():
    pricing = ModelPricing(input_per_million=0.1, output_per_million=0.5)
    input_tokens = 10_000
    output_tokens = True
    with pytest.raises(ValueError) as excinfo:
        calculate_cost(input_tokens, output_tokens, pricing)
    assert "Token counts must be integers." in str(excinfo.value)
