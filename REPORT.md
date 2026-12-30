# MetricMind AI V2 — Release Report

## Project summary

MetricMind AI V2 is a local-first assistant for exploring machine-learning experiment artifacts. The application reads bundled JSON evidence, returns deterministic answers for supported evidence-backed questions, and can use a locally hosted Qwen model through Ollama for natural-language interpretation. Conversation data is stored locally in SQLite.

The release also contains reusable Python modules for classification metrics, probability metrics, threshold evaluation, diagnostics, validated LLM request schemas, and evidence rendering. The interactive application (`bot.py`) uses the standard library; the analysis modules require the packages in `requirements.txt`.

## Project structure and setup

- `bot.py`: interactive application and artifact-management CLI.
- `artifacts/`: baseline metrics, runtime configuration, classification diagnostics, probability metrics, and threshold reliability results.
- `metricmind/`: reusable evaluation, diagnostics, LLM, and validation modules.
- `questions/`: V2 validation question bank.
- `reports/`: release question results and validation summaries.
- `check.py`: entry point for the V2 offline self-tests.

Use Python 3.10 or later. Install Ollama and download `qwen3.5:9b-q4_K_M` for model-backed questions. Install `requirements.txt` to use the reusable analysis modules. Run `python bot.py --self-test` for offline checks, `python bot.py --check` to check Ollama and model availability, and `python bot.py` to start the assistant.

## Recorded release validation

The bundled `reports/final_validation_summary_release.json` records:

- 100 questions completed, with no errors, empty results, or timeouts.
- 100/100 matches with the explicitly defined question-routing policy.
- 65 deterministic routes and 35 LLM routes.
- Passing Python compilation, offline self-test, health-check, and artifact-JSON validation indicators.

The routing result measures agreement with the release's stated routing policy; it is not an independent assessment of semantic routing accuracy. The included runtime configuration documents the environment used for the release and does not guarantee identical performance on other hardware.

## Running the checks

```bash
python check.py
python bot.py --check
```

The first command runs local offline tests and does not require Ollama. The second command checks the local Ollama server and configured model.
