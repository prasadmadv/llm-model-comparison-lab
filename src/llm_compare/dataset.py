"""Loading and validation for JSON prompt datasets."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TestCase:
    """A single prompt to run against one or more models."""

    id: str
    prompt: str


class DatasetError(ValueError):
    """Raised when a dataset cannot be read or fails validation."""


def load_dataset(path: str | Path) -> list[TestCase]:
    """Read and validate a JSON array of prompt test cases."""
    dataset_path = Path(path)

    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            data = json.load(dataset_file)
    except OSError as exc:
        raise DatasetError(
            f"Unable to read dataset file '{dataset_path}': {exc.strerror or exc}"
        ) from None
    except UnicodeDecodeError:
        raise DatasetError(
            f"Dataset file '{dataset_path}' is not valid UTF-8."
        ) from None
    except json.JSONDecodeError as exc:
        raise DatasetError(
            f"Dataset file '{dataset_path}' contains invalid JSON "
            f"at line {exc.lineno}, column {exc.colno}."
        ) from None

    if not isinstance(data, list):
        raise DatasetError("Dataset must be a top-level JSON array.")
    if not data:
        raise DatasetError("Dataset must contain at least one test case.")

    test_cases = []
    seen_ids: dict[str, int] = {}

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise DatasetError(f"Dataset item at index {index} must be a JSON object.")

        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise DatasetError(
                f"Dataset item at index {index} must have a non-empty string 'id'."
            )

        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise DatasetError(
                f"Dataset item at index {index} must have a non-empty string 'prompt'."
            )

        if case_id in seen_ids:
            raise DatasetError(
                f"Duplicate test case id {case_id!r} at index {index}; "
                f"first used at index {seen_ids[case_id]}."
            )

        seen_ids[case_id] = index
        test_cases.append(TestCase(id=case_id, prompt=prompt))

    return test_cases
