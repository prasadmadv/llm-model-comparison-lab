"""Export comparison results to JSON and CSV."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from llm_compare.runner import ComparisonResult


def export_json(
        results: list[ComparisonResult],
        output_path: Path
) -> None:
    """Export comparison results to json file."""
    data = [asdict(result) for result in results]

    parent_dir = output_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def export_csv(
        results: list[ComparisonResult],
        output_path: Path
) -> None:
    """Export comparison results to a CSV file."""

    fieldnames = [
        "case_id",
        "prompt",
        "provider",
        "model",
        "status",
        "response_text",
        "input_tokens",
        "output_tokens",
        "elapsed_seconds",
        "estimated_cost_usd",
        "error",
    ]

    parent_dir = output_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            response = result.response

            row = {
                "case_id": result.case_id,
                "prompt": result.prompt,
                "provider": result.provider,
                "model": result.model,
                "status": result.status,
                "response_text": response.text if response else None,
                "input_tokens": response.input_tokens if response else None,
                "output_tokens": response.output_tokens if response else None,
                "elapsed_seconds": result.elapsed_seconds,
                "estimated_cost_usd": result.estimated_cost_usd,
                "error": result.error,
            }

            writer.writerow(row)