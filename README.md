# MetricMind AI
### Local AI-Powered Classification Evaluation Assistant

MetricMind AI is a local AI-powered chatbot that helps users evaluate machine learning classification results through natural-language questions. It uses a locally running Qwen model to understand user requests and extract relevant numerical inputs, while Python performs the actual mathematical calculations.

The project combines natural-language understanding with deterministic metric computation to provide accurate, transparent, and reproducible classification evaluation results without relying on cloud AI services.

---

## Project Overview

Evaluating machine learning classification models often requires calculating multiple performance metrics, including precision, recall, specificity, accuracy, and F1-score.

MetricMind AI simplifies this process by allowing users to ask questions in natural language instead of manually applying mathematical formulas.

For example, users can ask:

- "Calculate precision if TP is 80 and FP is 20."
- "What is the recall when TP equals 90 and FN equals 10?"
- "Calculate the F1-score using precision 0.85 and recall 0.90."
- "Generate a classification report from this confusion matrix."

The local language model interprets the question, extracts the required information, and passes structured data to Python. Python validates the inputs and calculates the final numerical result.

## Key Features

- **Natural Language Understanding:** Accepts different natural-language formulations of classification metric questions.
- **Local AI Inference:** Uses Qwen3.5 through Ollama without cloud AI APIs.
- **Deterministic Calculations:** All metric calculations are performed using Python rather than relying on the language model to calculate numerical results.
- **Binary Classification Metrics:** Supports precision, recall, specificity, accuracy, F1-score, and F-beta score.
- **Confusion Matrix Analysis:** Generates classification evaluation results from confusion matrices.
- **Multiclass Evaluation:** Supports per-class, macro, micro, and weighted evaluation metrics.
- **Input Validation:** Handles missing, invalid, and incomplete inputs.
- **Clarification Handling:** Requests additional information when a question does not contain enough data.
- **Out-of-Scope Detection:** Refuses unrelated questions.
- **Automated Testing:** Includes a CSV-based test runner with numerical tolerance checking.

## System Architecture

MetricMind AI follows a simple three-stage processing pipeline:

```text
             User Question
                   |
                   v
       Local Qwen3.5 Model
              (Ollama)
                   |
                   v
       Structured JSON Extraction
                   |
                   v
        Python Input Validation
                   |
                   v
       Deterministic Calculation
                   |
                   v
          Response Generation
                   |
                   v
             User Output
```

### How It Works

1. The user submits a natural-language question.
2. The locally running Qwen model identifies the requested evaluation task and extracts relevant numerical values.
3. The model returns structured JSON containing the task and extracted inputs.
4. Python validates the extracted information.
5. Python performs the mathematical calculations using predefined formulas.
6. The chatbot returns an answer, asks for clarification, or refuses an unrelated request.

**Important:** The language model is responsible for understanding the question and extracting information. Python is responsible for numerical calculations.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Local AI Runtime | Ollama |
| Language Model | Qwen3.5 9B |
| Data Format | JSON |
| Test Dataset | CSV |
| Testing | Custom Python Test Runner |

The implementation uses Python's standard library and does not require third-party Python packages.

## Project Structure

```text
MetricMind-AI/
│
├── bot.py
├── check.py
├── questions.csv
├── REPORT.md
└── README.md
```

| File | Description |
|---|---|
| `bot.py` | Main chatbot implementation, input validation, and metric calculations. |
| `check.py` | Automated test runner for evaluating chatbot responses. |
| `questions.csv` | Test questions with expected response types and numerical values. |
| `REPORT.md` | Academic project report and testing summary. |
| `README.md` | Project documentation. |

## Installation and Setup

### Prerequisites

Before running MetricMind AI, make sure you have:

- Python 3.9 or later.
- Ollama installed.
- The required Qwen model downloaded locally.
- Sufficient available system memory to run the model.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/MetricMind-AI.git
cd MetricMind-AI
```

Replace `YOUR_USERNAME` with your GitHub username and adjust the repository name if necessary.

### Step 2: Install Ollama

Download and install Ollama:

https://ollama.com/download

### Step 3: Download the Model

Open a terminal and run:

```bash
ollama pull qwen3.5:9b-q4_K_M
```

### Step 4: Verify the Model

```bash
ollama list
```

Make sure the required Qwen model appears in the installed model list.

### Step 5: Run the Chatbot

Start Ollama and execute:

```bash
python bot.py
```

The chatbot will use the locally available model through Ollama.

## Running Tests

MetricMind AI includes a CSV-based testing system.

To execute the test suite:

```bash
python check.py
```

The test runner:

1. Loads test cases from `questions.csv`.
2. Sends each question to the chatbot.
3. Compares the actual response type with the expected type.
4. Checks numerical answers using a 1% relative tolerance.
5. Displays individual PASS or FAIL results.
6. Prints the final testing summary.

### Test Dataset

The current test dataset contains 27 test cases:

| Expected Response | Number of Cases |
|---|---:|
| Answer | 16 |
| Clarify | 8 |
| Refuse | 3 |
| **Total** | **27** |

Latest recorded test result: **27/27 passed (100%)**.

Additional manual testing included eight unseen questions and three edge cases, which also passed in the tested environment.

These results describe the tested environment and do not guarantee identical performance on every computer.

## Response Format

The chatbot returns a Python dictionary with three keys:

```python
{
    "type": "answer",
    "value": 0.8,
    "text": "The calculated precision is 0.80."
}
```

The response type can be:

| Type | Meaning |
|---|---|
| `answer` | A valid calculation result is available. |
| `clarify` | Additional or corrected input is required. |
| `refuse` | The question is outside the chatbot's supported scope. |

For clarification and refusal responses, the numerical `value` is `None`.

## Supported Evaluation Metrics

### Binary Classification

MetricMind AI supports:

- Precision
- Recall (Sensitivity)
- Specificity
- Accuracy
- F1-score
- F-beta score

### Multiclass Classification

The chatbot also supports:

- Per-class evaluation metrics
- Macro average
- Micro average
- Weighted average
- Confusion matrix-based classification reports

## Design Principles

The project follows several important principles:

**Local-First Processing:** AI inference runs locally through Ollama instead of depending on external cloud AI services.

**Separation of Responsibilities:** Natural-language understanding and mathematical computation are handled by separate components.

**Deterministic Numerical Results:** Python performs calculations using explicit formulas to reduce numerical inconsistency.

**Input Validation:** Invalid, incomplete, or unsupported inputs are handled before calculation.

**Testability:** A separate test runner makes it possible to evaluate the chatbot against predefined test cases.

## Limitations

- The chatbot requires Ollama and the configured local model to be available.
- Model inference speed and memory requirements depend on the host computer.
- The chatbot supports classification evaluation tasks rather than general-purpose conversations.
- Natural-language interpretation can still be affected by ambiguous or unusually phrased questions.
- Numerical results depend on correctly extracted and validated input values.

## Academic Project

**Course:** Introduction to Natural Language Processing (NLP)

**Project Name:** MetricMind AI — Classification Evaluation Assistant

**Student:** MD Sha Niamatullah

This project demonstrates how a locally deployed language model can interpret natural-language requests while conventional Python code performs reliable mathematical operations.

---

## License

This project was developed for educational and academic purposes.

