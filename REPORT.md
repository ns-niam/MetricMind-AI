# Natural Language Processing — Final Project Report

**Project:** MetricMind AI — Classification Evaluation Assistant  
**Student:** MD Sha Niamatullah

## Topic and Functionality
MetricMind AI is a local chatbot for binary and multiclass classification evaluation. It supports precision, recall, specificity, accuracy, F1, F-beta, all binary metrics, and confusion-matrix reports with per-class, macro, micro, and weighted scores.

## How the Bot Works
The local Qwen3.5 model runs through Ollama and extracts the requested metric and user-provided values as JSON. Python validates the extracted inputs and performs every calculation; the language model does not calculate metric values. The `reply(message)` function returns a dictionary containing `type`, `value`, and `text`: it answers supported questions, asks for missing or invalid information, and refuses off-topic requests. Confusion-matrix rows represent actual classes and columns represent predicted classes. The bot uses Python's standard library and the local Ollama API; it does not call a cloud AI service.

## Testing Results
The supplied `questions.csv` contains 27 test cases: 16 answer, 8 clarify, and 3 refuse. The final recorded test run passed **27/27 (100%)**, using a 1% relative tolerance for numeric answers. Eight additional unseen questions were also tested: five answer cases, two clarification cases, and one refusal case behaved as expected. These functional results were obtained in Colab with the local Ollama model; they do not establish the same speed or RAM use on every laptop.

## Three Development Errors and Fixes
1. **Recall phrasing — “What is recall if TP=80 and FN is 10?”** The initial missing-value check did not recognize the wording `FN is 10` and treated the FN value as missing. I expanded the pattern to accept optional words such as “is” and separators such as `=` or `:`.
2. **Alternative recall phrasing — “Calculate sensitivity from 80 TP cases and 10 FN cases.”** The initial check expected FN before its number, so it missed the `10 FN` word order. I added a pattern that also accepts a number before `FN` or “false negatives”.
3. **Missing matrix — “Please produce a multiclass classification report.”** The bot needed to ask for the confusion matrix instead of trying to generate a report without the required data. I added a pre-check that returns a `clarify` response requesting a square confusion matrix.

## Conclusion
MetricMind AI separates language understanding from deterministic calculation. Qwen extracts the intent and supplied values, while Python validates the data and computes the classification metrics.

**Run:** `python bot.py` (with Ollama and the configured model running).  
**Test:** `python check.py`.
