# Natural Language Processing — Final Project Report

**Project:** MetricMind AI — ML Classification Evaluation Assistant  
**Student Name:** MD Sha Niamatullah  
**Subject:** Natural Language Processing (NLP)

## 1. Topic

MetricMind AI is a chatbot for calculating and explaining Machine Learning classification evaluation metrics using confusion matrices. It supports binary and multiclass classification metrics, including Accuracy, Precision, Recall, Specificity, F1-score, F-beta, MCC, Cohen's Kappa, and Macro, Micro and Weighted averages.

## 2. How the Bot Works

The bot uses the Qwen3.5 9B model through Ollama to understand the user's question and extract the required information in JSON format. The model does not perform mathematical calculations.

Python functions validate the extracted inputs and calculate the requested metrics using mathematical formulas. The `reply(message)` function returns one of three response types:

- `answer` — when sufficient valid information is provided.
- `clarify` — when information is missing or invalid.
- `refuse` — when the question is outside the bot's topic.

The implementation uses Python standard-library functionality for the bot and its calculations.

## 3. Testing Results

The bot was tested using `check.py` with 51 test cases from `questions.csv`.

| Response Type | Passed |
|---|---:|
| Answer | 35/35 |
| Clarify | 8/8 |
| Refuse | 8/8 |
| **Total** | **51/51 (100%)** |

The final test run reported zero failures. Numerical answers were checked using the required 1% tolerance.

## 4. Three Issues Identified and Fixed

**Issue 1: Jaccard Index Calculation**

- Problem: The Jaccard calculation unnecessarily depended on True Negative (TN) values.
- Reason: The calculation path used an unnecessary dependency.
- Fix: Implemented the direct formula: TP / (TP + FP + FN).

**Issue 2: Invalid Confusion Matrix Handling**

- Problem: Non-square and all-zero matrices did not always produce the correct clarification message.
- Reason: Matrix validation and exception handling were not applied in the correct order.
- Fix: Added deterministic matrix validation and corrected exception handling.

**Issue 3: Macro, Micro and Weighted F1 Requests**

- Problem: Requests for a specific average F1-score sometimes returned the complete classification report.
- Reason: The request intent was not identified precisely.
- Fix: Added deterministic intent detection to identify the requested averaging method and calculate the specific F1-score.

## Conclusion

MetricMind AI combines natural-language understanding with deterministic Python calculations to provide classification evaluation results. After identifying and fixing the issues, the final test suite achieved 51 out of 51 successful test cases.
