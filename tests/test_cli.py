"""Tests for the command-line interface."""

import pytest

from llm_compare.cli import create_parser


def test_parser_accepts_openai_provider():
    parser = create_parser()

    args = parser.parse_args(["--provider", "openai"])

    assert args.provider == "openai"


def test_parser_accepts_gemini_provider():
    parser = create_parser()

    args = parser.parse_args(["--provider", "gemini"])

    assert args.provider == "gemini"


def test_parser_rejects_invalid_provider():
    parser = create_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--provider", "claude"])

    assert exc_info.value.code == 2
