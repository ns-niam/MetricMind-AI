# MetricMind AI V2

MetricMind AI is a local-first assistant for exploring machine-learning experiment results. It answers supported questions from bundled JSON artifacts, uses a local Ollama model for natural-language interpretation, and provides reusable Python modules for classification evaluation.

The interactive application in `bot.py` uses Python's standard library. The separate `metricmind/` modules provide evaluation and diagnostics functionality and use the optional packages listed in `requirements.txt`.

## Features

- Answers supported questions using bundled experiment evidence.
- Uses Ollama and Qwen locally by default; no cloud AI API is configured.
- Lists, searches, inspects, compares, and summarizes JSON artifacts.
- Produces deterministic artifact reports and CSV exports.
- Stores conversation sessions in a local SQLite database.
- Provides reusable classification, probability, threshold, and diagnostics engines.
- Redacts sensitive artifact fields from model context by default.
- Includes offline self-tests and checks for the bundled V2 question-bank results.

## Project structure

```text
MetricMind-AI/
├── .github/workflows/ci.yml
├── artifacts/
│   ├── classification_baseline_v1.json
│   ├── classification_diagnostics_v1.json
│   ├── classification_probability_v1.json
│   ├── runtime_config.json
│   └── threshold_statistical_reliability_v1.json
├── metricmind/
│   ├── core/
│   ├── diagnostics/
│   ├── llm/
│   ├── metrics/classification/
│   └── validation/
├── questions/
│   └── metricmind_question_bank_v1.csv
├── reports/
│   ├── final_100_question_results_release.csv
│   ├── final_100_question_results_release.json
│   ├── final_routing_mismatches_release.csv
│   └── final_validation_summary_release.json
├── bot.py
├── check.py
├── questions.csv
├── RELEASE_MANIFEST.json
└── requirements.txt
```

### Main files and directories

| Path | Purpose |
|---|---|
| `bot.py` | Interactive assistant, Ollama client, artifact tools, and command-line interface. |
| `check.py` | Offline self-tests and consistency checks for the V2 release question bank and results. |
| `artifacts/` | Bundled baseline, classification diagnostics, probability, threshold, and runtime JSON data. |
| `metricmind/metrics/classification/` | Classification metrics, probability metrics, threshold evaluation, and report generation. |
| `metricmind/diagnostics/` | Classification error and prediction-confidence diagnostics. |
| `metricmind/llm/` | Ollama client, prompts, and structured intent parsing. |
| `metricmind/validation/` | Artifact evidence extraction, numerical checks, and verified answer rendering. |
| `questions/metricmind_question_bank_v1.csv` | The 100-question V2 release question bank. |
| `reports/` | Recorded question-level and summary validation results. |
| `questions.csv` | A separate 27-case question set from the earlier version. |
| `RELEASE_MANIFEST.json` | File manifest for the uploaded V2 release. |
| `requirements.txt` | Dependencies for the reusable `metricmind/` modules. |

## Requirements

- Python 3.10 or later.
- Ollama for interactive model-backed questions.
- The configured Ollama model: `qwen3.5:9b-q4_K_M`.

The 9B model's memory and speed requirements depend on the computer. The runtime metadata bundled with this release records a Colab environment with Python 3.13.18 and a Tesla T4; that does not guarantee similar performance on a local machine or Codespace.

The main `bot.py` application does not require packages from `requirements.txt`. Install those packages only when using the reusable `metricmind/` evaluation and diagnostics modules.

### Evaluation modules

The classification engine supports accuracy, balanced accuracy, precision, recall, F1, F-beta, specificity, Matthews correlation coefficient, and Cohen's Kappa. The probability engine supports ROC-AUC, PR-AUC, log loss, Brier score, and expected calibration error. The threshold engine evaluates binary decision thresholds, optimizes thresholds against F1, balanced accuracy, Youden's J, or MCC, and can calculate bootstrap confidence intervals.

The engines accept true labels and predictions or probabilities as Python sequences:

```python
from metricmind.metrics.classification.engine import ClassificationEngine

result = ClassificationEngine().evaluate(
    y_true=[0, 0, 1, 1],
    y_pred=[0, 1, 1, 1],
    metrics=["accuracy", "precision", "recall", "f1"],
    averaging="binary",
)
print(result["metrics"])
```

## Installation and setup

### 1. Get the project

If you already have the repository open, change to its root directory:

```bash
cd /workspaces/MetricMind-AI
```

Otherwise, clone it and enter the project directory:

```bash
git clone https://github.com/ns-niam/MetricMind-AI.git
cd MetricMind-AI
```

### 2. Create a Python environment

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the optional analysis-module dependencies if you plan to use those modules:

```bash
python -m pip install -r requirements.txt
```

### 3. Install and start Ollama

Install Ollama using the [official download page](https://ollama.com/download). On Linux, the official installer can also be run with:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verify that the command is installed:

```bash
ollama --version
```

Start the Ollama service. If it does not start automatically, run this in a dedicated terminal and leave it running:

```bash
ollama serve
```

In another terminal, download the configured model and confirm that it is available:

```bash
ollama pull qwen3.5:9b-q4_K_M
ollama list
```

### 4. Check and run MetricMind

From the project root:

```bash
python bot.py --check
python bot.py
```

The health check succeeds only when Ollama is reachable and the configured model is installed. The interactive assistant exits with an error if either is unavailable.

## Using the assistant

When the app is running, type a question or enter a slash command. Type `/help` to see the command help and `/helpme` for example questions. Exit with `/exit`, `/quit`, or Ctrl+C.

| Command | Purpose |
|---|---|
| `/help` | Show command usage and examples. |
| `/status` | Show application, Ollama, model, and artifact status. |
| `/doctor` | Check local environment and artifact health. |
| `/artifacts` | List experiment JSON artifacts. |
| `/inspect FILE.json` | Inspect one artifact. |
| `/summary FILE.json` | Summarize an artifact and its numeric values. |
| `/search TEXT` | Search artifact names and JSON contents. |
| `/find TEXT` | Search artifact filenames. |
| `/compare FIRST.json SECOND.json` | Compare numeric values from two artifacts. |
| `/metrics FILE.json` | Extract numeric metrics from an artifact. |
| `/report FILE.json` | Generate a text report and save it under `reports/`. |
| `/metriccsv FILE.json` | Export numeric metrics to CSV. |
| `/session activate ID`, `/session rename ID TITLE`, `/session delete ID` | Manage saved sessions. |
| `/new [TITLE]` | Create and activate a session. |
| `/sessions [LIMIT]` | List saved sessions. |
| `/history [LIMIT]` | Show recent messages in the active session. |
| `/grep TEXT` | Search messages in the active session. |
| `/export [SESSION_ID]` | Export the current or selected session as JSON. |
| `/clear` | Start a new empty session and keep prior saved sessions. |
| `/refresh` | Rebuild the artifact index. |
| `/model` | Show the configured model or inspect model metadata. |
| `/settings` | Show active runtime settings. |
| `/version` | Show application and Ollama version information. |
| `/helpme` | Show example questions. |
| `/exit` | End the interactive session. |

## Command-line examples

Show all CLI options:

```bash
python bot.py --help
```

Run one question, list artifacts, or inspect a particular artifact:

```bash
python bot.py --ask "Explain the confusion matrix."
python bot.py --list-artifacts
python bot.py --inspect classification_diagnostics_v1.json
```

Compare artifacts or export a metric table:

```bash
python bot.py --compare classification_baseline_v1.json classification_diagnostics_v1.json
python bot.py --metric-csv classification_probability_v1.json
```

`--ask` can return a bundled evidence-based answer without Ollama when the question matches a supported deterministic route. Other questions require the local Ollama service and model.

## Configuration

The CLI options can override the default project and Ollama settings:

| Option | Environment variable | Default |
|---|---|---|
| `--project-root` | `METRICMIND_ROOT` | Directory containing `bot.py`. |
| `--ollama-host` | `OLLAMA_HOST` | `http://127.0.0.1:11434`. |
| `--model` | `OLLAMA_MODEL` | `qwen3.5:9b-q4_K_M`. |
| `--timeout` | `METRICMIND_TIMEOUT` | `300` seconds. |

For example, use a different model or Ollama endpoint with:

```bash
python bot.py --ollama-host http://127.0.0.1:11434 --model qwen3.5:9b-q4_K_M
```

The app uses the directory containing `bot.py` as the default project root even when launched from another working directory. Set `--project-root` or `METRICMIND_ROOT` when using artifacts stored elsewhere.

## Checks and validation

Run the project's offline checks:

```bash
python check.py
```

This runs the 11 built-in offline self-tests and checks that the 100 V2 questions align with their recorded release results. It does not make new Ollama requests or rerun the 100 questions.

GitHub Actions runs the same checks on pushes and pull requests targeting `main`, on Python 3.10 and 3.13. The workflow also installs the optional analysis dependencies and smoke-tests the metric modules. Ollama is not needed for CI.

There is no deployment job because this is a local command-line application and no deployment target is configured.

Run only the built-in self-tests:

```bash
python bot.py --self-test
```

Check Ollama and model availability:

```bash
python bot.py --check
```

Compile the Python sources:

```bash
python -m compileall -q bot.py check.py metricmind
```

The release report records 100 completed questions, zero execution errors/timeouts, and 100/100 agreement with the defined routing policy. This is agreement with the stated policy, not an independent measurement of semantic accuracy.

## Data, logs, and privacy

- Experiment input is read from JSON files in `artifacts/`.
- The default Ollama endpoint is local. If configured to use another endpoint, questions and selected artifact context are sent to that endpoint.
- Conversation sessions are stored in `logs/metricmind_sessions.sqlite3`.
- Application logs are written to `logs/bot.log`.
- Session and metric exports are stored under `exports/`; generated text reports are stored under `reports/`.
- Sensitive artifact fields are redacted from model context by default. Do not disable redaction for untrusted or sensitive datasets.

The project does not include the trained model itself. Ollama downloads and manages that model separately.

## Troubleshooting

### `ollama: command not found`

Ollama is not installed or is not on `PATH`. Install it from the [official download page](https://ollama.com/download), then run `ollama --version`.

### `Ollama server is unavailable` or connection refused

Start Ollama with `ollama serve` and leave that terminal open. In another terminal, run `python bot.py --check`.

### Configured model is unavailable

Download the exact configured model and check it with `ollama list`:

```bash
ollama pull qwen3.5:9b-q4_K_M
ollama list
```

### Model is too slow or runs out of memory

The Qwen 9B model may exceed the available memory or compute resources, especially in a Codespace. Use a machine with more resources or configure a smaller Ollama model with `--model` or `OLLAMA_MODEL`.

### Missing package when importing a `metricmind/` module

Activate the project's virtual environment and install the optional dependencies:

```bash
python -m pip install -r requirements.txt
```

## License

This project is distributed under the MIT License. See [LICENSE](./LICENSE).
