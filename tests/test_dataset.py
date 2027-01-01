"""Tests for JSON prompt dataset loading and validation."""

import json

import pytest

from llm_compare.dataset import DatasetError, load_dataset
from llm_compare.dataset import TestCase as DatasetTestCase


def write_dataset(tmp_path, data):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_dataset_preserves_order_and_prompt_text(tmp_path):
    data = [
        {"id": " first ", "prompt": "  Keep this prompt as written.\n"},
        {"id": "second", "prompt": "Second prompt."},
    ]
    path = write_dataset(tmp_path, data)

    test_cases = load_dataset(path)

    assert test_cases == [
        DatasetTestCase(id=" first ", prompt="  Keep this prompt as written.\n"),
        DatasetTestCase(id="second", prompt="Second prompt."),
    ]


def test_load_dataset_returns_frozen_test_cases(tmp_path):
    path = write_dataset(tmp_path, [{"id": "one", "prompt": "Prompt."}])
    test_case = load_dataset(path)[0]

    with pytest.raises(AttributeError):
        test_case.prompt = "Changed prompt"


def test_load_dataset_rejects_invalid_json(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("[not valid JSON", encoding="utf-8")

    with pytest.raises(DatasetError, match="contains invalid JSON"):
        load_dataset(path)


@pytest.mark.parametrize("data", [{"cases": []}, "not an array", None, 42])
def test_load_dataset_rejects_non_array_top_level_values(tmp_path, data):
    path = write_dataset(tmp_path, data)

    with pytest.raises(DatasetError, match="top-level JSON array"):
        load_dataset(path)


def test_load_dataset_rejects_empty_array(tmp_path):
    path = write_dataset(tmp_path, [])

    with pytest.raises(DatasetError, match="at least one test case"):
        load_dataset(path)


@pytest.mark.parametrize("item", [None, "prompt", 12, []])
def test_load_dataset_rejects_non_object_entries(tmp_path, item):
    path = write_dataset(tmp_path, [item])

    with pytest.raises(DatasetError, match="index 0 must be a JSON object"):
        load_dataset(path)


@pytest.mark.parametrize("case_id", [None, 12, "", "   "])
def test_load_dataset_rejects_missing_or_invalid_ids(tmp_path, case_id):
    item = {"prompt": "A valid prompt."}
    if case_id is not None:
        item["id"] = case_id
    path = write_dataset(tmp_path, [item])

    with pytest.raises(DatasetError, match="index 0.*'id'"):
        load_dataset(path)


@pytest.mark.parametrize("prompt", [None, 12, "", " \t\n "])
def test_load_dataset_rejects_missing_or_invalid_prompts(tmp_path, prompt):
    item = {"id": "valid-id"}
    if prompt is not None:
        item["prompt"] = prompt
    path = write_dataset(tmp_path, [item])

    with pytest.raises(DatasetError, match="index 0.*'prompt'"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_ids_and_identifies_both_indexes(tmp_path):
    path = write_dataset(
        tmp_path,
        [
            {"id": "duplicate", "prompt": "First prompt."},
            {"id": "duplicate", "prompt": "Second prompt."},
        ],
    )

    with pytest.raises(DatasetError, match="index 1; first used at index 0"):
        load_dataset(path)


def test_load_dataset_reports_missing_file(tmp_path):
    path = tmp_path / "missing.json"

    with pytest.raises(DatasetError, match="Unable to read dataset file"):
        load_dataset(path)
