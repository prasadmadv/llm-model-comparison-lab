"""Tests for CLI parsing, provider construction, and execution."""

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from llm_compare import cli
from llm_compare.dataset import TestCase as DatasetTestCase
from llm_compare.providers import LLMResponse, ProviderError
from llm_compare.runner import ComparisonResult, ProviderTarget


@pytest.mark.parametrize(
    ("providers", "expected"),
    [
        (["openai"], ["openai"]),
        (["gemini"], ["gemini"]),
        (["openai", "gemini"], ["openai", "gemini"]),
    ],
)
def test_parser_accepts_provider_selections(providers, expected):
    args = cli.create_parser().parse_args(["--providers", *providers])

    assert args.providers == expected


def test_parser_requires_providers():
    with pytest.raises(SystemExit) as exc_info:
        cli.create_parser().parse_args([])

    assert exc_info.value.code == 2


def test_parser_rejects_invalid_provider():
    with pytest.raises(SystemExit) as exc_info:
        cli.create_parser().parse_args(["--providers", "claude"])

    assert exc_info.value.code == 2


@pytest.mark.parametrize("output", ["cli", "csv", "json"])
def test_parser_accepts_output_choices(output):
    args = cli.create_parser().parse_args(["--providers", "openai", "--output", output])

    assert args.output == output


def test_parser_rejects_invalid_output_choice():
    with pytest.raises(SystemExit) as exc_info:
        cli.create_parser().parse_args(["--providers", "openai", "--output", "xml"])

    assert exc_info.value.code == 2


def test_parser_sets_default_arguments():
    args = cli.create_parser().parse_args(["--providers", "openai"])

    assert args.dataset == "data/sample.json"
    assert args.pricing == "config/pricing.json"
    assert args.output == "cli"
    assert args.output_file is None
    assert args.openai_model == "gpt-6-luna"
    assert args.gemini_model == "gemini-3.5-flash-lite"


def test_parser_accepts_custom_models_and_paths():
    args = cli.create_parser().parse_args(
        [
            "--providers",
            "openai",
            "gemini",
            "--openai-model",
            "custom-openai-model",
            "--gemini-model",
            "custom-gemini-model",
            "--dataset",
            "fixtures/prompts.json",
            "--pricing",
            "fixtures/prices.json",
            "--output-file",
            "out/custom.csv",
        ]
    )

    assert args.openai_model == "custom-openai-model"
    assert args.gemini_model == "custom-gemini-model"
    assert args.dataset == "fixtures/prompts.json"
    assert args.pricing == "fixtures/prices.json"
    assert args.output_file == "out/custom.csv"


@pytest.mark.parametrize(
    ("providers", "expected_names"),
    [
        (["openai"], ["openai"]),
        (["gemini"], ["gemini"]),
        (["openai", "gemini"], ["openai", "gemini"]),
    ],
)
def test_create_provider_targets_instantiates_only_selected_providers(
    monkeypatch, providers, expected_names
):
    openai_instance = object()
    gemini_instance = object()
    openai_factory = Mock(return_value=openai_instance)
    gemini_factory = Mock(return_value=gemini_instance)
    monkeypatch.setattr(cli, "OpenAIProvider", openai_factory)
    monkeypatch.setattr(cli, "GeminiProvider", gemini_factory)
    args = cli.create_parser().parse_args(
        [
            "--providers",
            *providers,
            "--openai-model",
            "openai-custom",
            "--gemini-model",
            "gemini-custom",
        ]
    )

    targets = cli.create_provider_targets(args)

    assert [target.name for target in targets] == expected_names
    assert openai_factory.call_count == int("openai" in providers)
    assert gemini_factory.call_count == int("gemini" in providers)
    assert [target.provider for target in targets] == [
        openai_instance if name == "openai" else gemini_instance
        for name in expected_names
    ]
    assert [target.model for target in targets] == [
        "openai-custom" if name == "openai" else "gemini-custom"
        for name in expected_names
    ]


def test_main_runs_comparison_and_prints_terminal_results(monkeypatch, capsys):
    test_cases = [DatasetTestCase(id="case-1", prompt="Explain Python.")]
    pricing_config = {"openai": {}}
    provider = Mock()
    targets = [ProviderTarget(name="openai", model="custom-model", provider=provider)]
    results = [
        ComparisonResult(
            case_id="case-1",
            prompt="Explain Python.",
            provider="openai",
            model="custom-model",
            status="success",
            response=LLMResponse(
                provider="openai",
                model="custom-model",
                text="Python is a programming language.",
                input_tokens=10,
                output_tokens=20,
            ),
            elapsed_seconds=1.25,
            error=None,
            estimated_cost_usd=0.000011,
        )
    ]
    load_dataset = Mock(return_value=test_cases)
    load_pricing = Mock(return_value=pricing_config)
    create_targets = Mock(return_value=targets)
    run = Mock(return_value=results)
    monkeypatch.setattr(cli, "load_dataset", load_dataset)
    monkeypatch.setattr(cli, "load_pricing", load_pricing)
    monkeypatch.setattr(cli, "create_provider_targets", create_targets)
    monkeypatch.setattr(cli, "run_comparison", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-compare",
            "--providers",
            "openai",
            "--dataset",
            "custom/prompts.json",
            "--pricing",
            "custom/pricing.json",
        ],
    )

    cli.main()

    load_dataset.assert_called_once_with("custom/prompts.json")
    load_pricing.assert_called_once_with("custom/pricing.json")
    run.assert_called_once_with(
        test_cases=test_cases,
        targets=targets,
        pricing_config=pricing_config,
    )
    output = capsys.readouterr().out
    assert "Loaded 1 test cases." in output
    assert "Test case: case-1" in output
    assert "Provider: openai" in output
    assert "Response: Python is a programming language." in output


def test_main_reports_provider_configuration_errors(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_dataset", Mock(return_value=[]))
    monkeypatch.setattr(cli, "load_pricing", Mock(return_value={}))
    monkeypatch.setattr(
        cli,
        "create_provider_targets",
        Mock(side_effect=ProviderError("OPENAI_API_KEY is required.")),
    )
    monkeypatch.setattr(sys, "argv", ["llm-compare", "--providers", "openai"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert "OPENAI_API_KEY is required." in capsys.readouterr().err


@pytest.mark.parametrize(
    ("output_format", "default_path", "exporter_name"),
    [
        ("csv", "results/comparison.csv", "export_csv"),
        ("json", "results/comparison.json", "export_json"),
    ],
)
def test_main_exports_to_default_filename(
    monkeypatch, tmp_path, output_format, default_path, exporter_name
):
    exporter = Mock()
    monkeypatch.setattr(cli, "load_dataset", Mock(return_value=[]))
    monkeypatch.setattr(cli, "load_pricing", Mock(return_value={}))
    monkeypatch.setattr(cli, "create_provider_targets", Mock(return_value=[]))
    monkeypatch.setattr(cli, "run_comparison", Mock(return_value=[]))
    monkeypatch.setattr(cli, exporter_name, exporter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["llm-compare", "--providers", "openai", "--output", output_format],
    )

    cli.main()

    exporter.assert_called_once_with([], Path(default_path))


@pytest.mark.parametrize(
    ("output_format", "output_file", "exporter_name"),
    [
        ("csv", "custom/results.csv", "export_csv"),
        ("json", "custom/results.json", "export_json"),
    ],
)
def test_main_exports_to_custom_filename(
    monkeypatch, output_format, output_file, exporter_name
):
    exporter = Mock()
    monkeypatch.setattr(cli, "load_dataset", Mock(return_value=[]))
    monkeypatch.setattr(cli, "load_pricing", Mock(return_value={}))
    monkeypatch.setattr(cli, "create_provider_targets", Mock(return_value=[]))
    monkeypatch.setattr(cli, "run_comparison", Mock(return_value=[]))
    monkeypatch.setattr(cli, exporter_name, exporter)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-compare",
            "--providers",
            "openai",
            "--output",
            output_format,
            "--output-file",
            output_file,
        ],
    )

    cli.main()

    exporter.assert_called_once_with([], Path(output_file))
