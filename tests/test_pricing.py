import json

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
