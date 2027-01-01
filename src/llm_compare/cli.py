"""Command-line interface for LLM Model Comparison Lab."""

import argparse

from llm_compare import __version__


def create_parser() -> argparse.ArgumentParser:
    """Create and configure the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="llm-compare",
        description="Compare responses from multiple LLM models.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    parser.add_argument(
        "--provider",
        choices=["openai", "gemini"],
        help="Specify the LLM model to compare.",
    )

    return parser


def main() -> None:
    """Run the command-line application."""
    parser = create_parser()
    args = parser.parse_args()

    if args.provider:
        print(f"Selected provider: {args.provider}")


if __name__ == "__main__":
    main()
