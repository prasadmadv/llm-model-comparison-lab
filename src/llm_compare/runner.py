"""Synchronous execution of prompt comparisons across provider targets."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from llm_compare.dataset import TestCase
from llm_compare.metrics import calculate_cost
from llm_compare.pricing import PricingConfig
from llm_compare.providers.base import LLMProvider
from llm_compare.providers.errors import ProviderError
from llm_compare.providers.models import LLMResponse


@dataclass(frozen=True)
class ProviderTarget:
    """A provider instance paired with its display name and model identifier."""

    name: str
    model: str
    provider: LLMProvider


@dataclass
class ComparisonResult:
    """The outcome and elapsed time for one case/target pair."""

    case_id: str
    prompt: str
    provider: str
    model: str
    status: Literal["success", "error"]
    response: LLMResponse | None
    elapsed_seconds: float
    error: str | None
    estimated_cost_usd: float | None = None


def run_comparison(
    test_cases: Sequence[TestCase],
    targets: Sequence[ProviderTarget],
    pricing_config: PricingConfig | None = None,
) -> list[ComparisonResult]:
    """Run every test case against every provider target in stable order."""
    results = []

    for test_case in test_cases:
        for target in targets:
            model_pricing = (
                pricing_config.get(target.name, {}).get(target.model)
                if pricing_config is not None
                else None
            )

            started_at = perf_counter()
            try:
                response = target.provider.generate(test_case.prompt, target.model)
            except ProviderError as exc:
                elapsed_seconds = perf_counter() - started_at
                results.append(
                    ComparisonResult(
                        case_id=test_case.id,
                        prompt=test_case.prompt,
                        provider=target.name,
                        model=target.model,
                        status="error",
                        response=None,
                        elapsed_seconds=elapsed_seconds,
                        error=str(exc),
                        estimated_cost_usd=None,
                    )
                )
            else:
                elapsed_seconds = perf_counter() - started_at
                estimated_cost_usd = calculate_cost(
                    response.input_tokens,
                    response.output_tokens,
                    model_pricing,
                )

                results.append(
                    ComparisonResult(
                        case_id=test_case.id,
                        prompt=test_case.prompt,
                        provider=target.name,
                        model=target.model,
                        status="success",
                        response=response,
                        elapsed_seconds=elapsed_seconds,
                        error=None,
                        estimated_cost_usd=estimated_cost_usd,
                    )
                )

    return results
