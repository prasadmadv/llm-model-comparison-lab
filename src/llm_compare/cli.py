"""Command-line interface for LLM Model Comparison Lab."""

import argparse
from pathlib import Path

from llm_compare import __version__
from llm_compare.dataset import load_dataset
from llm_compare.exporters import export_csv, export_json
from llm_compare.pricing import load_pricing
from llm_compare.providers.errors import ProviderError
from llm_compare.providers.gemini_provider import GeminiProvider
from llm_compare.providers.openai_provider import OpenAIProvider
from llm_compare.runner import ProviderTarget, run_comparison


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
        "--providers",
        nargs="+",
        choices=["openai", "gemini"],
        required=True,
        help="One or more providers to compare.",
    )

    parser.add_argument(
        "--dataset",
        default="data/sample.json",
        help="Path to the JSON dataset.",
    )

    parser.add_argument(
        "--pricing",
        default="config/pricing.json",
        help="Path to the pricing configuration.",
    )

    parser.add_argument(
        "--output",
        choices=["cli", "csv", "json"],
        default="cli",
        help="Choose where to display or export comparison results.",
    )

    parser.add_argument(
        "--output-file",
        help="Optional output file path for CSV or JSON.",
    )

    parser.add_argument(
        "--openai-model",
        default="gpt-6-luna",
        help="OpenAI model identifier.",
    )

    parser.add_argument(
        "--gemini-model",
        default="gemini-3.5-flash-lite",
        help="Gemini model identifier.",
    )

    return parser


def create_provider_targets(args: argparse.Namespace) -> list[ProviderTarget]:
    """Create provider targets based on CLI arguments."""
    targets = []

    if "openai" in args.providers:
        targets.append(
            ProviderTarget(
                name="openai",
                model=args.openai_model,
                provider=OpenAIProvider(),
            )
        )

    if "gemini" in args.providers:
        targets.append(
            ProviderTarget(
                name="gemini",
                model=args.gemini_model,
                provider=GeminiProvider(),
            )
        )

    return targets


def display_results(results) -> None:
    """Display comparison results in the terminal."""
    for result in results:
        print("\n" + "=" * 60)
        print(f"Test case: {result.case_id}")
        print(f"Provider: {result.provider}")
        print(f"Model: {result.model}")
        print(f"Status: {result.status}")
        print(f"Latency: {result.elapsed_seconds:.2f} seconds")

        if result.response:
            print(f"Response: {result.response.text}")
            print(f"Input tokens: {result.response.input_tokens}")
            print(f"Output tokens: {result.response.output_tokens}")

        if result.estimated_cost_usd is not None:
            print(f"Estimated cost: ${result.estimated_cost_usd:.6f}")
        else:
            print("Estimated cost: Unavailable")

        if result.error:
            print(f"Error: {result.error}")


def main() -> None:
    """Run the command-line application."""
    parser = create_parser()
    args = parser.parse_args()

    try:
        test_cases = load_dataset(args.dataset)
        print(f"Loaded {len(test_cases)} test cases.")
        pricing_config = load_pricing(args.pricing)
        print("Loaded pricing configuration.")
        targets = create_provider_targets(args)
        print(f"Loaded {len(targets)} providers.")

        results = run_comparison(
            test_cases=test_cases,
            targets=targets,
            pricing_config=pricing_config,
        )

        if args.output == "cli":
            display_results(results)

        elif args.output == "csv":
            output_path = Path(args.output_file or "results/comparison.csv")
            export_csv(results, output_path)
            print(f"Results exported to {output_path}")

        elif args.output == "json":
            output_path = Path(args.output_file or "results/comparison.json")
            export_json(results, output_path)
            print(f"Results exported to {output_path}")

    except (ProviderError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
