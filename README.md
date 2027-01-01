# LLM Model Comparison Lab

A small Python command-line tool for comparing large language models with identical test cases and a consistent evaluation process.

## Goal

Run the same prompts against multiple LLMs and compare their responses, latency, token usage, and estimated API cost. The project is designed as a compact, reproducible AI engineering portfolio project.

## MVP scope

- Integrate at least two providers: OpenAI and Google Gemini.
- Load a small, version-controlled JSON test dataset.
- Run identical test cases against selected models.
- Capture model responses and elapsed time.
- Capture input/output token usage when exposed by the provider.
- Estimate cost using configurable per-token pricing (never hard-code assumed current prices).
- Export raw results to JSON and CSV.
- Include automated tests for core logic and provider-independent behaviour.

## Out of scope

Web UI, FastAPI, database, RAG, agents, fine-tuning, deployment, and elaborate automated quality judging.

## Tech stack

- Python 3.13+
- Official provider SDKs
- pytest
- JSON and CSV

## Setup

```bash
git clone https://github.com/prasadmadv/llm-model-comparison-lab.git
cd llm-model-comparison-lab
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and development dependencies once `pyproject.toml` is added:

```bash
pip install -e ".[dev]"
```

Create a local `.env` file for provider API keys. Never commit credentials. See `.env.example` when available.

## Planned usage

The final CLI will accept a dataset and selected models, run comparisons, and write JSON/CSV results. Exact command syntax will be documented after implementation.

## Evaluation approach

Use the same prompts and controlled settings for each model. Compare:
- Response quality (human-reviewed rubric)
- Latency
- Input/output tokens where available
- Estimated cost based on explicitly configured pricing
- Reliability / errors

Provider capabilities and usage metadata differ; missing metrics will be represented as unavailable rather than fabricated.

## Roadmap

1. Project configuration and CLI foundation
2. OpenAI and Gemini provider adapters
3. Dataset loading and comparison runner
4. Latency, token and cost metrics
5. JSON and CSV exports
6. Automated tests, usage documentation, and v1.0 release

## Definition of done

- At least two providers can run the same test cases.
- Results include responses and measured latency.
- Token usage is recorded when available.
- Cost estimates use configurable pricing.
- JSON and CSV exports work.
- Automated tests pass without requiring live API credentials.
- Setup and usage instructions are complete.
- No secrets are committed.

## Timebox

Initial MVP target: six hours of focused implementation. Optional enhancements are deferred rather than expanding the MVP.

## License

MIT
