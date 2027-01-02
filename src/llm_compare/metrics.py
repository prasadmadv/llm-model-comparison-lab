from llm_compare.pricing import ModelPricing


def calculate_cost(
    input_tokens: int | None, output_tokens: int | None, pricing: ModelPricing | None
) -> float | None:
    """
    Calculate the cost of using a model based on input and output tokens
      and pricing rates.
    """

    if input_tokens is None or output_tokens is None or pricing is None:
        return None

    if (
        not isinstance(input_tokens, int)
        or not isinstance(output_tokens, int)
        or isinstance(input_tokens, bool)
        or isinstance(output_tokens, bool)
    ):
        raise ValueError("Token counts must be integers.")

    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    input_cost = (input_tokens / 1_000_000) * pricing.input_per_million
    output_cost = (output_tokens / 1_000_000) * pricing.output_per_million

    total_cost = input_cost + output_cost

    return total_cost
