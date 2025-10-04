# Argument Experiment

Run side-by-side evaluations of single-agent question answering versus multi-agent debates on SQuAD 2.0 using configurable LLM personas.

## Features
- Real LLM-backed agents with pluggable providers (OpenAI, Anthropic) and persona presets.
- Debate orchestration with optional judge agent that selects a winner and final answer.
- Baseline evaluation loop for comparison plus metric summaries (Exact Match, F1).
- Command-line script for driving full experiments and future-ready package structure for extending to other datasets.

## Repository Layout
- `argument_experiment/`: Core package with agent abstractions, debate logic, evaluation helpers, and persona presets.
- `run_experiment.py`: CLI entry point that runs both baseline and debate evaluations on SQuAD 2.0.
- `prompt.md`: Project scratchpad for roadmap, dataset notes, and changelog.
- `requirements.txt`: Minimal dependency set for running the experiments.

## Prerequisites
- Python 3.10+ (tested with CPython; virtual environment recommended).
- API access to at least one supported provider. Set an API key either via the CLI flag `--api-key` or an environment variable (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`).
- Hugging Face `datasets` downloads the SQuAD 2.0 validation split on first run (~80 MB); ensure the runtime can write to the standard cache directory or set `HF_DATASETS_CACHE`.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Export the API key you plan to use:
```bash
export OPENAI_API_KEY="sk-..."
# or
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Running Experiments
The CLI compares a baseline agent against a debate between two or more personas.

```bash
python run_experiment.py \
  --provider openai \
  --model gpt-4o-mini \
  --limit 25 \
  --personas "defensive,aggressive" \
  --max-rounds 3
```

Key flags:
- `--limit`: Number of SQuAD validation examples to evaluate (`0` evaluates the entire split).
- `--personas`: Comma-separated persona names for debaters (see `argument_experiment/personas.py`).
- `--baseline-persona`: Swap the default baseline behaviour with any preset persona.
- `--judge-persona`: Use a persona for the judge agent; omit or pass `--disable-judge` to rely on the final debater response.
- `--show-config`: Print the resolved configuration (model, sampling params, chosen personas) before running.

The script prints metric summaries for the baseline and debate runs. For programmatic use, import helpers from `argument_experiment.runner`.

## Extending the Framework
- **New Personas:** Add functions in `argument_experiment/personas.py` that return `Persona` instances and register them in `PRESET_PERSONAS`.
- **Alternative Datasets:** Use `argument_experiment.evaluation.QAEvaluator` with your own example loader, or replicate `load_squad_examples` for another dataset.
- **Custom Answer Selection:** Pass `answer_selector` to `DebateEvaluator` when you need more complex winner aggregation logic.

## Docker Usage
Build the image locally:
```bash
docker build -t argument-experiment .
```

Run it with your API key mounted as an environment variable:
```bash
docker run --rm \
  -e OPENAI_API_KEY=${OPENAI_API_KEY} \
  argument-experiment --provider openai --model gpt-4o-mini --limit 10
```

Override `--provider`, `--model`, and personas as needed. The container caches datasets under `/root/.cache/huggingface`; mount a host volume if you want to persist downloads.

## Troubleshooting
- **Missing Dependencies:** `ImportError` for `datasets`, `openai`, or `anthropic` usually means `pip install -r requirements.txt` was skipped.
- **API Key Errors:** Confirm the correct environment variable name or pass `--api-key` directly.
- **Dataset Download Failures:** Ensure outbound network access is allowed and the Hugging Face cache directory is writable.

## License
No license has been specified. Add one if you plan to distribute the project.
