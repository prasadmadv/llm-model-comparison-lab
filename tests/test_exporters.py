import csv
import json

from llm_compare.exporters import export_csv, export_json
from llm_compare.providers import LLMResponse
from llm_compare.runner import ComparisonResult


def test_export_json_writes_successful_results(tmp_path):
    """Test that export_json writes successful results to a JSON file."""

    result = ComparisonResult(
        case_id="case-1",
        prompt="Explain Python.",
        provider="openai",
        model="model-a",
        status="success",
        response=LLMResponse(
            provider="openai",
            model="model-a",
            text="Python is a programming language.",
            input_tokens=10,
            output_tokens=20,
        ),
        elapsed_seconds=1.25,
        error=None,
        estimated_cost_usd=0.000011,
    )

    output_path = tmp_path / "results" / "comparison.json"

    export_json([result], output_path)

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert len(data) == 1

    exported = data[0]

    assert exported["case_id"] == "case-1"
    assert exported["provider"] == "openai"
    assert exported["model"] == "model-a"
    assert exported["status"] == "success"
    assert exported["elapsed_seconds"] == 1.25
    assert exported["estimated_cost_usd"] == 0.000011

    assert exported["response"]["text"] == "Python is a programming language."
    assert exported["response"]["input_tokens"] == 10
    assert exported["response"]["output_tokens"] == 20

def test_export_json_preserves_failed_results(tmp_path):
    result = ComparisonResult(
        case_id="case-2",
        prompt="Explain Python.",
        provider="gemini",
        model="model-b",
        status="error",
        response=None,
        elapsed_seconds=0.75,
        error="Provider request failed.",
        estimated_cost_usd=None,
    )

    output_path = tmp_path / "failed.json"

    export_json([result], output_path)

    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    exported = data[0]

    assert exported["status"] == "error"
    assert exported["response"] is None
    assert exported["error"] == "Provider request failed."
    assert exported["estimated_cost_usd"] is None
    assert exported["elapsed_seconds"] == 0.75

def test_export_json_creates_output_directory(tmp_path):
    result = ComparisonResult(
        case_id="case-1",
        prompt="Explain Python.",
        provider="openai",
        model="model-a",
        status="success",
        response=LLMResponse(
            provider="openai",
            model="model-a",
            text="Python is a programming language.",
            input_tokens=10,
            output_tokens=20,
        ),
        elapsed_seconds=1.25,
        error=None,
        estimated_cost_usd=0.000011,
    )

    output_path = tmp_path / "nested" / "results" / "comparison.json"

    export_json([result], output_path)

    assert output_path.exists()
    assert output_path.is_file()

def test_export_csv_writes_successful_results(tmp_path):
    result = ComparisonResult(
        case_id="case-1",
        prompt="Explain Python.",
        provider="openai",
        model="model-a",
        status="success",
        response=LLMResponse(
            provider="openai",
            model="model-a",
            text="Python is a programming language.",
            input_tokens=10,
            output_tokens=20,
        ),
        elapsed_seconds=1.25,
        error=None,
        estimated_cost_usd=0.000011,
    )

    output_path = tmp_path / "results" / "comparison.csv"
    export_csv([result], output_path=output_path)

    with output_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == 1
    exported = rows[0]

    assert exported["case_id"] == "case-1"
    assert exported["provider"] == "openai"
    assert exported["model"] == "model-a"
    assert exported["status"] == "success"
    assert exported["response_text"] == "Python is a programming language."
    assert exported["input_tokens"] == "10"
    assert exported["output_tokens"] == "20"
    assert float(exported["elapsed_seconds"]) == 1.25
    assert float(exported["estimated_cost_usd"]) == 0.000011
    assert exported["error"] == ""

def test_export_csv_preserves_failed_results(tmp_path):
    result = ComparisonResult(
        case_id="case-2",
        prompt="Explain Python.",
        provider="gemini",
        model="model-b",
        status="error",
        response=None,
        elapsed_seconds=0.75,
        error="Provider request failed.",
        estimated_cost_usd=None,
    )

    output_path = tmp_path / "failed.csv"

    export_csv([result], output_path)

    with output_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    exported = rows[0]

    assert exported["status"] == "error"
    assert exported["response_text"] == ""
    assert exported["input_tokens"] == ""
    assert exported["output_tokens"] == ""
    assert exported["estimated_cost_usd"] == ""
    assert exported["error"] == "Provider request failed."