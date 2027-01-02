import json
from unittest import result

import pytest

from llm_compare.pricing import ModelPricing, PricingError, load_pricing


def test_load_pricing_returns_model_pricing_objects(tmp_path):
    pricing_data = {
        "openai": {
            "gpt-4.1-mini": {
                "input_per_million": 0.4,
                "output_per_million": 1.6,
            }
        }
    }

    pricing_file = tmp_path / "pricing.json"

    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(pricing_data, file)

    result = load_pricing(pricing_file)

    assert "openai" in result
    assert isinstance(result["openai"]["gpt-4.1-mini"], ModelPricing)
    assert result["openai"]["gpt-4.1-mini"].input_per_million == 0.4
    assert result["openai"]["gpt-4.1-mini"].output_per_million == 1.6


def test_load_pricing_raises_error_when_file_missing(tmp_path):
    pricing_file = tmp_path / "non_existent_pricing.json"

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


def test_invalid_json_raises_error(tmp_path):
    pricing_file = tmp_path / "invalid_pricing.json"

    invalid_json = "{invalid_json: true"

    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(invalid_json, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


def test_unicode_decode_error_raises_error(tmp_path):
    pricing_file = tmp_path / "invalid_utf8_pricing.json"

    invalid_utf8_content = b"\x80\x81\x82"

    with pricing_file.open("wb") as file:
        file.write(invalid_utf8_content)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


@pytest.mark.parametrize(
    "invalid_data",
    [
        [],
        "hello",
        123,
        None,
    ],
)
def test_invalid_top_level_json_structure_raises_error(tmp_path, invalid_data):
    pricing_file = tmp_path / "invalid_structures.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(invalid_data, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


def test_empty_pricing_configuration_raises_error(tmp_path):
    pricing_file = tmp_path / "empty_pricing.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump({}, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


@pytest.mark.parametrize(
    "missing_pricing_fields",
    [
        {"openai": {"gpt-4.1-mini": {"input_per_million": 0.4}}},
        {"openai": {"gpt-4.1-mini": {"output_per_million": 1.6}}},
        {"openai": {"gpt-4.1-mini": {}}},
    ],
)
def test_missing_pricing_fields_raises_error(tmp_path, missing_pricing_fields):
    pricing_file = tmp_path / "missing_fields_pricing.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(missing_pricing_fields, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


@pytest.mark.parametrize(
    "invalid_rate",
    [
        "0.4",
        True,
        -0.4,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_input_pricing_values_raises_error(tmp_path, invalid_rate):
    pricing_data = {
        "openai": {
            "gpt-4.1-mini": {
                "input_per_million": invalid_rate,
                "output_per_million": 1.6,
            }
        }
    }
    pricing_file = tmp_path / "invalid_pricing_values.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(pricing_data, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


@pytest.mark.parametrize(
    "invalid_rate",
    [
        "0.4",
        True,
        -0.4,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_output_pricing_values_raises_error(tmp_path, invalid_rate):
    pricing_data = {
        "openai": {
            "gpt-4.1-mini": {
                "input_per_million": 0.4,
                "output_per_million": invalid_rate,
            }
        }
    }
    pricing_file = tmp_path / "invalid_pricing_values.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(pricing_data, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


@pytest.mark.parametrize(
    "invalid_provider_model_structures",
    [
        {"openai": "not-a-model-dictionary"},
        {"openai": {"": {"input_per_million": 0.4, "output_per_million": 1.6}}},
        {"openai": {"gpt-4.1-mini": [0.4, 1.6]}},
        {"": {"gpt-4.1-mini": {}}},
    ],
)
def test_invalid_provider_model_structures_raises_error(
    tmp_path, invalid_provider_model_structures
):
    pricing_file = tmp_path / "invalid_provider_model_structures.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(invalid_provider_model_structures, file)

    with pytest.raises(PricingError):
        load_pricing(pricing_file)


def test_load_pricing_supports_multiple_providers_and_models(tmp_path):
    pricing_data = {
        "openai": {
            "gpt-4.1-mini": {
                "input_per_million": 0.4,
                "output_per_million": 1.6,
            },
            "gpt-6-luna": {
                "input_per_million": 0.8,
                "output_per_million": 3.2,
            },
        },
        "gemini": {
            "gemini-3.5-flash-lite": {
                "input_per_million": 0.5,
                "output_per_million": 2.0,
            }
        },
    }

    pricing_file = tmp_path / "multiple_providers_pricing.json"
    with pricing_file.open("w", encoding="utf-8") as file:
        json.dump(pricing_data, file)

    result = load_pricing(pricing_file)

    assert "openai" in result
    assert "gemini" in result
    assert isinstance(result["openai"]["gpt-4.1-mini"], ModelPricing)
    assert isinstance(result["openai"]["gpt-6-luna"], ModelPricing)
    assert isinstance(result["gemini"]["gemini-3.5-flash-lite"], ModelPricing)
    assert result["openai"]["gpt-4.1-mini"].input_per_million == 0.4
    assert result["openai"]["gpt-4.1-mini"].output_per_million == 1.6
    assert result["gemini"]["gemini-3.5-flash-lite"].input_per_million == 0.5
    assert result["gemini"]["gemini-3.5-flash-lite"].output_per_million == 2.0
    assert result["openai"]["gpt-6-luna"].input_per_million == 0.8
    assert result["openai"]["gpt-6-luna"].output_per_million == 3.2
