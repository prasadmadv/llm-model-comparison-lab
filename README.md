# LLM Model Comparison Lab

A small, synchronous command-line tool for running the same prompt dataset against selected OpenAI and Google Gemini models. It records responses, provider-reported token usage, elapsed time, and estimated cost when matching pricing is configured.

## Project purpose

This project is a compact portfolio example of provider-neutral Python interfaces, validated input files, repeatable model comparisons, and machine-readable results. It sends identical dataset prompts to each selected provider/model pair and keeps provider-specific SDK response handling inside adapters.

## Key features

- OpenAI and Google Gemini provider adapters.
- One or both providers selected in a run.
- Explicit, configurable model identifiers.
- Validated JSON prompt datasets and JSON pricing configuration.
- Per-call elapsed time and input/output token usage when available.
- Estimated cost from user-maintained per-million-token rates.
- Terminal, CSV, and JSON results.
- Per-request provider failure isolation: one failed call does not discard other results.
- Automated tests that mock provider calls and do not need API credentials.

## Architecture and execution workflow

```text
CLI arguments
    ├── load and validate dataset
    ├── load and validate pricing configuration
    ├── create selected provider/model targets
    └── run every dataset case against every target
            ├── normalize each successful response
            ├── measure each request's elapsed time
            ├── estimate cost when pricing and token usage are available
            └── retain an error result when a provider request fails
                    ↓
             terminal, CSV, or JSON output
```

`LLMProvider` defines the shared synchronous `generate(prompt, model)` interface. OpenAI and Gemini adapters return the common `LLMResponse` model. The runner works with provider instances and model identifiers and does not depend on either SDK's response type.

## Technology stack and requirements

- Python 3.13 or newer (`pyproject.toml` declares `requires-python = ">=3.13"`).
- Official `openai` and `google-genai` Python SDKs.
- `argparse` for the CLI; JSON and CSV from the Python standard library.
- pytest and Ruff for development checks.

## Installation

```bash
git clone https://github.com/prasadmadv/llm-model-comparison-lab.git
cd llm-model-comparison-lab
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Python 3.13 or newer is required. Check that `python3 --version` reports 3.13 or newer; if it does not, use the executable for an installed Python 3.13+ version (for example, `python3.13 -m venv .venv`) to create the environment.

The editable install includes the runtime provider SDKs and the `llm-compare` command. The `dev` extra installs pytest and Ruff.

Check the installed command:

```bash
llm-compare --version
```

## Environment variables and API key configuration

The selected provider reads its key from the process environment:

| Provider | Environment variable |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |

For a current shell, set only the key or keys needed for your run:

```bash
export OPENAI_API_KEY="your-openai-api-key"
export GEMINI_API_KEY="your-gemini-api-key"
```

`.env.example` lists both variable names with empty values. The application does **not** load `.env` files automatically. If you keep local values in `.env`, create it from the example, edit it locally, then source it into the shell before running the command:

```bash
cp .env.example .env
# Edit .env and add your keys, then:
set -a
. ./.env
set +a
```

`.env` files are ignored by Git. Do not commit API keys or include them in command output.

## Dataset configuration and JSON format

The default dataset is [`data/sample.json`](data/sample.json). It is a top-level JSON array. Every item must contain a unique, non-blank string `id` and a non-blank string `prompt`:

```json
[
  {
    "id": "factual-explanation",
    "prompt": "Why does the Moon appear to change shape during the month?"
  },
  {
    "id": "rewrite-sentence",
    "prompt": "Rewrite this sentence to be clearer: The team made a report about the project."
  }
]
```

Add cases by appending objects with new IDs. The loader rejects unreadable or malformed JSON, a non-array top level, an empty array, non-object entries, missing or invalid fields, and duplicate IDs. It checks that IDs and prompts are not blank but preserves their original string contents.

Use `--dataset PATH` to select a different JSON file. Paths are resolved from the current working directory.

## Pricing configuration and custom pricing files

The default pricing file is [`config/pricing.json`](config/pricing.json). Its structure is provider name, model identifier, then input and output rates per one million tokens:

```json
{
  "openai": {
    "gpt-6-luna": {
      "input_per_million": 0.1,
      "output_per_million": 0.5
    }
  },
  "gemini": {
    "gemini-3.5-flash-lite": {
      "input_per_million": 0.3,
      "output_per_million": 2.5
    }
  }
}
```

The rates in `config/pricing.json` are illustrative example values, not verified current provider prices. Pricing is not synchronized automatically; users are responsible for checking and maintaining accurate rates. Rates must be finite, non-negative numbers. Both rate fields are required for every configured model.

Execution and pricing configuration are independent. A model can run even when its provider or model has no pricing entry. In that case, estimated cost is unavailable (`None` internally), not zero. Cost is also unavailable if either token count is missing. Use a custom file with `--pricing PATH`.

## CLI arguments and defaults

| Option | Behavior | Default / choices |
| --- | --- | --- |
| `--version` | Print the installed CLI version and exit. | No value |
| `--providers` | Select one or more providers. Required. | Choices: `openai`, `gemini` |
| `--dataset` | JSON prompt dataset path. | `data/sample.json` |
| `--pricing` | JSON pricing configuration path. | `config/pricing.json` |
| `--output` | Select the output destination. | `cli`; choices: `cli`, `csv`, `json` |
| `--output-file` | Override the CSV or JSON output path. Ignored for `--output cli`. | No explicit value; defaults depend on output format |
| `--openai-model` | Model identifier passed to the OpenAI adapter. | `gpt-6-luna` (implementation default) |
| `--gemini-model` | Model identifier passed to the Gemini adapter. | `gemini-3.5-flash-lite` (implementation default) |

Provider names and model identifiers are separate. The listed defaults are implementation defaults only; they are not a recommendation or a guarantee that the IDs are available to every account. The model options are passed to the selected SDK as supplied. Users may need to provide model IDs supported by their own API accounts with `--openai-model` and `--gemini-model`; the application does not discover or validate available models in advance.

## Usage examples

Run with OpenAI only:

```bash
llm-compare --providers openai
```

Run with Gemini only:

```bash
llm-compare --providers gemini
```

Run both providers against each dataset prompt:

```bash
llm-compare --providers openai gemini
```

Choose custom model identifiers:

```bash
llm-compare --providers openai gemini \
  --openai-model YOUR_OPENAI_MODEL_ID \
  --gemini-model YOUR_GEMINI_MODEL_ID
```

Replace the placeholders with model identifiers available to your provider accounts.

Choose a custom dataset:

```bash
llm-compare --providers openai --dataset data/my-prompts.json
```

Choose a custom pricing file:

```bash
llm-compare --providers openai --pricing config/my-pricing.json
```

Print results in the terminal (the default):

```bash
llm-compare --providers openai --output cli
```

Export CSV to the default `results/comparison.csv` path:

```bash
llm-compare --providers openai --output csv
```

Export JSON to the default `results/comparison.json` path:

```bash
llm-compare --providers gemini --output json
```

Set a custom output filename:

```bash
llm-compare --providers openai gemini \
  --output json \
  --output-file results/my-run.json
```

For a custom CSV filename, use `--output csv --output-file results/my-run.csv`.

## Terminal, CSV, and JSON output formats

- **Terminal (`--output cli`)** prints one section per case/provider/model result, including status, latency, response and available token counts, estimated cost or `Unavailable`, and any error message.
- **CSV (`--output csv`)** writes one row per result. Columns include case ID, prompt, provider, model, status, response text, token counts, elapsed seconds, estimated cost, and error. Missing response fields and unavailable cost are empty CSV cells.
- **JSON (`--output json`)** writes a JSON array of result objects. A successful result's `response` is a nested object. Failed results have `response: null`; unavailable cost is `null`.

CSV and JSON exporters create parent output directories when needed. The default export directory is `results/`, which is ignored by Git.

## Latency, token usage, and cost calculation

The runner measures each provider call separately with a monotonic performance clock. It records input and output token counts when the provider SDK returns them. OpenAI usage is read from the Responses API usage fields; Gemini usage is read from `usage_metadata`.

Cost is calculated as:

```text
(input_tokens / 1,000,000 * input_per_million)
+ (output_tokens / 1,000,000 * output_per_million)
```

The rates come only from the selected provider/model entry in the pricing file. Missing provider pricing, missing model pricing, or missing input/output token usage produces an unavailable cost, not a zero-cost claim.

## Error handling and provider failure isolation

Dataset and pricing files are validated before comparison. File, JSON, and schema problems are reported as command-line errors. Missing credentials are reported as provider configuration errors.

During execution, provider API errors are translated to `ProviderError` with safe provider/status information. The runner stores an error result for that case/provider/model pair and continues with remaining pairs. A failed request has no response and no estimated cost. Unexpected programming exceptions are not broadly swallowed.

## Automated testing

Install the development dependencies with `python -m pip install -e ".[dev]"`, then run:

```bash
pytest -v
ruff check .
ruff format --check .
```

Provider SDK calls are mocked in automated tests. The suite does not make live API requests and does not require API credentials.

## Current limitations

- Execution is synchronous and sequential; there is no parallel request execution.
- Inputs are text prompts from a local JSON file. There is no streaming or multimodal dataset workflow.
- Available providers and CLI options are explicitly defined in the application. There is no automatic model discovery.
- Pricing is user-maintained. There is no automatic pricing synchronization.
- Token counts depend on provider response metadata and may be unavailable.
- Estimated cost is an estimate based on the configured per-million-token rates and returned token counts.
- The current CLI has no interactive configuration or persistent run history.

## Future roadmap

Possible follow-up work, separate from the current implementation, includes shared generation controls supported by both adapters, clearer run summaries, and release/CI polish. These are ideas, not implemented features. The current project does not include a web UI, database, RAG, agents, fine-tuning, or automated quality scoring.

## License

The repository does not currently contain a `LICENSE` file, so its license is unspecified. Do not treat the project as MIT-licensed unless and until an intended license file is added.
