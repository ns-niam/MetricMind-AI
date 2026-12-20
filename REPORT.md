# Natural Language Processing — Final Project Report

**Project:** MetricMind AI — Classification Evaluation Assistant  
**Student:** MD Sha Niamatullah

## Topic and Functionality
MetricMind AI is a local chatbot for evaluating binary and multiclass classification results. It supports precision, recall, specificity, accuracy, F1, F-beta, all binary metrics, and confusion-matrix reports with per-class, macro, micro, and weighted scores.

## How the Bot Works
A local Qwen3.5 model, served through Ollama, extracts the task and values from a natural-language question as JSON. Python validates the inputs and performs all calculations; the language model does not calculate metric values. The `reply(message)` function returns a dictionary with `type`, `value`, and `text`. It answers supported questions, asks for missing or invalid information, and refuses unrelated requests. Matrix rows represent actual classes and columns represent predicted classes. HTTP requests use no fixed timeout so slow CPU inference is not stopped by a timer.

## Testing and Performance
The supplied `questions.csv` contains 27 test cases: 16 answer, 8 clarify, and 3 refuse cases. The latest test run passed **27/27 (100%)**, with a 1% relative numeric tolerance. Eight additional unseen questions were manually tested: five answers, two clarifications, and one refusal behaved as expected. In the tested Colab environment, five repeated `bot.reply()` calls took 2.88, 2.92, 3.05, 3.14, and 3.16 seconds (average **3.03 seconds**). These results describe that test environment and do not guarantee the same latency or RAM compatibility on another computer.

Run the bot with Ollama running and the configured model available: `python bot.py`. Run the CSV tests with: `python check.py`.

## Issues Addressed
1. **Missing input handling:** incomplete recall and classification-report requests now ask for the missing FN value or confusion matrix instead of being rejected as unrelated.
2. **Invalid confusion matrices:** the Python validator checks square shape, non-negative whole-number entries, and all-zero matrices before calculating scores.
3. **Undefined scores and averaging:** safe division handles zero denominators, while macro, micro, and weighted averages are calculated in Python to keep numerical results deterministic.

## Conclusion
MetricMind AI separates language understanding from deterministic metric calculation. The local model extracts the user's intent and supplied values, while Python validates the data and produces the numerical result.
