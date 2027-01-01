import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelPricing:
    """Pricing information for a specific model."""

    input_per_million: float
    output_per_million: float


PricingConfig = dict[str, dict[str, ModelPricing]]


class PricingError(ValueError):
    """Raised when pricing information cannot be read or fails validation."""


def load_pricing(path: str | Path) -> PricingConfig:
    """Load and validate model pricing from a JSON file."""

    pricing_path = Path(path)

    try:
        with pricing_path.open(encoding="utf-8") as pricing_file:
            data = json.load(pricing_file)

    except OSError as exc:
        raise PricingError(
            f"Unable to read pricing file '{pricing_path}': {exc.strerror or exc}"
        ) from None

    except UnicodeDecodeError:
        raise PricingError(
            f"Pricing file '{pricing_path}' is not valid UTF-8."
        ) from None

    except json.JSONDecodeError as exc:
        raise PricingError(
            f"Pricing file '{pricing_path}' contains invalid JSON "
            f"at line {exc.lineno}, column {exc.colno}."
        ) from None

    if not isinstance(data, dict):
        raise PricingError("Pricing configuration must be a JSON object.")

    if not data:
        raise PricingError("Pricing configuration cannot be empty.")

    pricing_config: PricingConfig = {}

    for provider, models in data.items():
        if not isinstance(provider, str) or not provider.strip():
            raise PricingError(f"Invalid provider name: '{provider}'")
        if not isinstance(models, dict):
            raise PricingError(
                f"Invalid model configuration for provider '{provider}': "
                f"expected a JSON object."
            )

        pricing_config[provider] = {}

        for model, rates in models.items():
            if not isinstance(model, str) or not model.strip():
                raise PricingError(
                    f"Invalid model name: '{model}' for provider '{provider}'"
                )
            if not isinstance(rates, dict):
                raise PricingError(
                    f"Invalid pricing rates for model '{model}' "
                    f"of provider '{provider}': expected a JSON object."
                )

            if "input_per_million" not in rates or "output_per_million" not in rates:
                raise PricingError(
                    f"Missing pricing rates for model '{model}' "
                    f"of provider '{provider}': "
                    f"expected 'input_per_million' and 'output_per_million'."
                )

            input_rate = rates["input_per_million"]
            output_rate = rates["output_per_million"]

            if (
                not isinstance(input_rate, (int, float))
                or isinstance(input_rate, bool)
                or input_rate < 0
                or not math.isfinite(input_rate)
            ):
                raise PricingError(
                    f"Invalid input_per_million rate '{input_rate}' "
                    f"for model '{model}' of provider '{provider}': "
                    f"expected a finite, non-negative number."
                )

            if (
                not isinstance(output_rate, (int, float))
                or isinstance(output_rate, bool)
                or output_rate < 0
                or not math.isfinite(output_rate)
            ):
                raise PricingError(
                    f"Invalid output_per_million rate '{output_rate}' "
                    f"for model '{model}' of provider '{provider}': "
                    f"expected a finite, non-negative number."
                )

            pricing_config[provider][model] = ModelPricing(
                input_per_million=float(input_rate),
                output_per_million=float(output_rate),
            )

    return pricing_config
