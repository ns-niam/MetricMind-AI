from __future__ import annotations

import ast
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence


MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
REQUEST_TIMEOUT = 600

INSTRUCTIONS = """You are the information-extraction component of MetricMind AI.
The topic is machine-learning classification evaluation using confusion matrices.
You must understand the user's request and extract values only. NEVER calculate a metric.
All arithmetic is performed by the Python program.

Return exactly one JSON object with this schema:
{
  "topic": "classification_evaluation" or "other",
  "request_type": "single_metric", "all_metrics", "multiclass_evaluation" or "other",
  "metric": "accuracy", "precision", "recall", "specificity", "f1", "fbeta",
            "error_rate", "npv", "fpr", "fnr", "fdr", "prevalence",
            "balanced_accuracy", "jaccard", "gmean", "mcc", "cohen_kappa",
            or null,
  "average": "macro", "micro", "weighted" or null,
  "beta": number or null,
  "tp": integer or null,
  "fp": integer or null,
  "fn": integer or null,
  "tn": integer or null,
  "confusion_matrix": square array of non-negative integers or null
}

Choose request_type as follows:
- single_metric: the user asks for one metric, such as precision, F1, MCC, or macro F1.
- all_metrics: the user asks for all supported binary metrics from TP, FP, FN, TN.
- multiclass_evaluation: the user asks for a multiclass/classification report or class-wise results.
- other: the request is not about classification evaluation.

For a multiclass confusion matrix, rows represent actual classes and columns represent
predicted classes. Copy its numbers exactly and do not transpose it.
For binary counts, TP means true positives, FP false positives, FN false negatives,
and TN true negatives. Extract only numbers explicitly given by the user.
Do not invent missing values. Use null when a value is absent or unclear.
If the user asks for F-beta, extract beta. If beta is not stated, use null.
If the user asks for macro/micro/weighted averaging, extract that average.
If a user asks for ROC-AUC, PR-AUC, log loss, Brier score, or another metric that requires
probability scores rather than a confusion matrix, keep the topic as classification_evaluation
but set request_type to single_metric and put the requested metric name in metric.
Understand ordinary wording, common abbreviations, and minor spelling mistakes.
Return JSON only. Do not include Markdown or explanations outside the JSON object."""


METRIC_ALIASES = {
    "accuracy": "accuracy",
    "acc": "accuracy",
    "error_rate": "error_rate",
    "misclassification_rate": "error_rate",
    "precision": "precision",
    "ppv": "precision",
    "positive_predictive_value": "precision",
    "recall": "recall",
    "sensitivity": "recall",
    "tpr": "recall",
    "true_positive_rate": "recall",
    "specificity": "specificity",
    "tnr": "specificity",
    "true_negative_rate": "specificity",
    "f1": "f1",
    "f1_score": "f1",
    "fbeta": "fbeta",
    "f_beta": "fbeta",
    "f_beta_score": "fbeta",
    "npv": "npv",
    "negative_predictive_value": "npv",
    "fpr": "fpr",
    "false_positive_rate": "fpr",
    "fnr": "fnr",
    "false_negative_rate": "fnr",
    "fdr": "fdr",
    "false_discovery_rate": "fdr",
    "prevalence": "prevalence",
    "balanced_accuracy": "balanced_accuracy",
    "jaccard": "jaccard",
    "iou": "jaccard",
    "intersection_over_union": "jaccard",
    "gmean": "gmean",
    "geometric_mean": "gmean",
    "mcc": "mcc",
    "matthews_correlation_coefficient": "mcc",
    "cohen_kappa": "cohen_kappa",
    "kappa": "cohen_kappa",
}

AVERAGES = {"macro", "micro", "weighted"}
AVERAGED_METRICS = {"precision", "recall", "specificity", "f1", "fbeta"}
RATIO_METRICS = {
    "accuracy",
    "error_rate",
    "precision",
    "recall",
    "specificity",
    "f1",
    "fbeta",
    "npv",
    "fpr",
    "fnr",
    "fdr",
    "prevalence",
    "balanced_accuracy",
    "jaccard",
    "gmean",
}


class MetricInputError(ValueError):
    """Raised when extracted metric inputs are missing or invalid."""


class ModelResponseError(RuntimeError):
    """Raised when Ollama cannot return a valid extraction result."""


def validate_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricInputError("{} must be a whole number.".format(name))
    if not math.isfinite(float(value)) or int(value) != value:
        raise MetricInputError("{} must be a whole number.".format(name))
    result = int(value)
    if result < 0:
        raise MetricInputError("{} cannot be negative.".format(name))
    return result


def validate_beta(beta: Any) -> float:
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise MetricInputError("Please provide a positive beta value for F-beta.")
    value = float(beta)
    if not math.isfinite(value) or value <= 0:
        raise MetricInputError("Beta must be a positive finite number.")
    return value


def normalize_confusion_matrix(matrix: Any) -> List[List[int]]:
    if not isinstance(matrix, (list, tuple)):
        raise MetricInputError("Please provide a confusion matrix as a square array.")

    size = len(matrix)
    if size < 2:
        raise MetricInputError("A confusion matrix must contain at least two classes.")

    normalized: List[List[int]] = []
    for row_index, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) != size:
            raise MetricInputError("The confusion matrix must be square (same rows and columns).")
        normalized.append([
            validate_count(value, "Matrix value at row {}, column {}".format(row_index, col_index))
            for col_index, value in enumerate(row)
        ])

    if sum(sum(row) for row in normalized) == 0:
        raise MetricInputError("The confusion matrix cannot contain only zeros.")

    return normalized


def safe_divide(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return numerator / denominator


def calculate_precision(tp: int, fp: int) -> Optional[float]:
    return safe_divide(tp, tp + fp)


def calculate_recall(tp: int, fn: int) -> Optional[float]:
    return safe_divide(tp, tp + fn)


def calculate_specificity(tn: int, fp: int) -> Optional[float]:
    return safe_divide(tn, tn + fp)


def calculate_fbeta(
    precision: Optional[float],
    recall: Optional[float],
    beta: float = 1.0,
) -> Optional[float]:
    beta_value = validate_beta(beta)
    if precision is None or recall is None:
        return None

    beta_squared = beta_value ** 2
    denominator = beta_squared * precision + recall
    return safe_divide((1.0 + beta_squared) * precision * recall, denominator)


def calculate_cohen_kappa(matrix: Any) -> Optional[float]:
    normalized = normalize_confusion_matrix(matrix)
    size = len(normalized)
    total = sum(sum(row) for row in normalized)
    row_totals = [sum(row) for row in normalized]
    column_totals = [
        sum(normalized[row][column] for row in range(size))
        for column in range(size)
    ]

    observed = sum(normalized[index][index] for index in range(size)) / total
    expected = sum(
        row_totals[index] * column_totals[index]
        for index in range(size)
    ) / (total ** 2)
    return safe_divide(observed - expected, 1.0 - expected)


def calculate_binary_metrics(
    tp: Any,
    fp: Any,
    fn: Any,
    tn: Any,
    beta: float = 1.0,
) -> Dict[str, Optional[float]]:
    tp_value = validate_count(tp, "TP")
    fp_value = validate_count(fp, "FP")
    fn_value = validate_count(fn, "FN")
    tn_value = validate_count(tn, "TN")
    beta_value = validate_beta(beta)

    total = tp_value + fp_value + fn_value + tn_value
    if total == 0:
        raise MetricInputError("The total number of observations cannot be zero.")

    precision = calculate_precision(tp_value, fp_value)
    recall = calculate_recall(tp_value, fn_value)
    specificity = calculate_specificity(tn_value, fp_value)

    mcc_denominator = math.sqrt(
        (tp_value + fp_value)
        * (tp_value + fn_value)
        * (tn_value + fp_value)
        * (tn_value + fn_value)
    )

    binary_matrix = [[tn_value, fp_value], [fn_value, tp_value]]

    return {
        "accuracy": (tp_value + tn_value) / total,
        "error_rate": (fp_value + fn_value) / total,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": calculate_fbeta(precision, recall, 1.0),
        "fbeta": calculate_fbeta(precision, recall, beta_value),
        "npv": safe_divide(tn_value, tn_value + fn_value),
        "fpr": safe_divide(fp_value, fp_value + tn_value),
        "fnr": safe_divide(fn_value, fn_value + tp_value),
        "fdr": safe_divide(fp_value, fp_value + tp_value),
        "prevalence": (tp_value + fn_value) / total,
        "balanced_accuracy": (
            (recall + specificity) / 2.0
            if recall is not None and specificity is not None
            else None
        ),
        "jaccard": safe_divide(tp_value, tp_value + fp_value + fn_value),
        "gmean": (
            math.sqrt(recall * specificity)
            if recall is not None and specificity is not None
            else None
        ),
        "mcc": safe_divide(tp_value * tn_value - fp_value * fn_value, mcc_denominator),
        "cohen_kappa": calculate_cohen_kappa(binary_matrix),
    }


def calculate_single_binary_metric(
    metric: str,
    tp: Any = None,
    fp: Any = None,
    fn: Any = None,
    tn: Any = None,
    beta: Any = None,
) -> Optional[float]:
    required_inputs = {
        "accuracy": ("tp", "fp", "fn", "tn"),
        "error_rate": ("tp", "fp", "fn", "tn"),
        "precision": ("tp", "fp"),
        "recall": ("tp", "fn"),
        "specificity": ("tn", "fp"),
        "f1": ("tp", "fp", "fn"),
        "fbeta": ("tp", "fp", "fn"),
        "npv": ("tn", "fn"),
        "fpr": ("fp", "tn"),
        "fnr": ("fn", "tp"),
        "fdr": ("fp", "tp"),
        "prevalence": ("tp", "fp", "fn", "tn"),
        "balanced_accuracy": ("tp", "fp", "fn", "tn"),
        "jaccard": ("tp", "fp", "fn"),
        "gmean": ("tp", "fp", "fn", "tn"),
        "mcc": ("tp", "fp", "fn", "tn"),
        "cohen_kappa": ("tp", "fp", "fn", "tn"),
    }

    if metric not in required_inputs:
        raise MetricInputError("This metric is not supported by MetricMind AI.")

    raw_values = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    missing = [name.upper() for name in required_inputs[metric] if raw_values[name] is None]
    if missing:
        raise MetricInputError("Missing required value(s): {}.".format(", ".join(missing)))

    counts: Dict[str, int] = {}
    for name in required_inputs[metric]:
        counts[name] = validate_count(raw_values[name], name.upper())

    if metric == "precision":
        return calculate_precision(counts["tp"], counts["fp"])
    if metric == "recall":
        return calculate_recall(counts["tp"], counts["fn"])
    if metric == "specificity":
        return calculate_specificity(counts["tn"], counts["fp"])
    if metric == "f1":
        return calculate_fbeta(
            calculate_precision(counts["tp"], counts["fp"]),
            calculate_recall(counts["tp"], counts["fn"]),
            1.0,
        )
    if metric == "fbeta":
        if beta is None:
            raise MetricInputError("Please provide beta to calculate the F-beta score.")
        beta_value = validate_beta(beta)
        return calculate_fbeta(
            calculate_precision(counts["tp"], counts["fp"]),
            calculate_recall(counts["tp"], counts["fn"]),
            beta_value,
        )
    if metric == "npv":
        return safe_divide(counts["tn"], counts["tn"] + counts["fn"])
    if metric == "fpr":
        return safe_divide(counts["fp"], counts["fp"] + counts["tn"])
    if metric == "fnr":
        return safe_divide(counts["fn"], counts["fn"] + counts["tp"])
    if metric == "fdr":
        return safe_divide(counts["fp"], counts["fp"] + counts["tp"])

    if metric == "jaccard":
        return safe_divide(
            counts["tp"],
            counts["tp"] + counts["fp"] + counts["fn"],
        )

    full = {name: validate_count(raw_values[name], name.upper()) for name in ("tp", "fp", "fn", "tn")}
    result = calculate_binary_metrics(
        full["tp"], full["fp"], full["fn"], full["tn"],
        beta=1.0 if beta is None else beta,
    )
    return result[metric]


def get_class_counts(matrix: Any) -> List[Dict[str, int]]:
    normalized = normalize_confusion_matrix(matrix)
    size = len(normalized)
    total = sum(sum(row) for row in normalized)
    row_totals = [sum(row) for row in normalized]
    column_totals = [
        sum(normalized[row][column] for row in range(size))
        for column in range(size)
    ]

    results: List[Dict[str, int]] = []
    for index in range(size):
        tp_value = normalized[index][index]
        fp_value = column_totals[index] - tp_value
        fn_value = row_totals[index] - tp_value
        tn_value = total - tp_value - fp_value - fn_value
        results.append({
            "tp": tp_value,
            "fp": fp_value,
            "fn": fn_value,
            "tn": tn_value,
            "support": row_totals[index],
        })
    return results


def calculate_multiclass_mcc(matrix: Any) -> Optional[float]:
    normalized = normalize_confusion_matrix(matrix)
    size = len(normalized)
    total = sum(sum(row) for row in normalized)
    rows = [sum(row) for row in normalized]
    columns = [
        sum(normalized[row][column] for row in range(size))
        for column in range(size)
    ]
    correct = sum(normalized[index][index] for index in range(size))

    numerator = correct * total - sum(
        rows[index] * columns[index]
        for index in range(size)
    )
    row_term = total ** 2 - sum(value ** 2 for value in rows)
    column_term = total ** 2 - sum(value ** 2 for value in columns)
    denominator = math.sqrt(row_term * column_term)
    return safe_divide(numerator, denominator)


def _average_defined_values(values: Sequence[Optional[float]]) -> Optional[float]:
    if not values or any(value is None for value in values):
        return None
    return sum(float(value) for value in values) / len(values)


def _weighted_average(
    values: Sequence[Optional[float]],
    supports: Sequence[int],
) -> Optional[float]:
    included = [(value, support) for value, support in zip(values, supports) if support > 0]
    if not included or any(value is None for value, _ in included):
        return None
    denominator = sum(support for _, support in included)
    numerator = sum(float(value) * support for value, support in included)
    return safe_divide(numerator, denominator)


def calculate_classification_report(
    matrix: Any,
    beta: float = 1.0,
) -> Dict[str, Any]:
    normalized = normalize_confusion_matrix(matrix)
    beta_value = validate_beta(beta)
    total = sum(sum(row) for row in normalized)
    counts = get_class_counts(normalized)
    size = len(normalized)

    class_metrics: List[Dict[str, Any]] = []
    for index, item in enumerate(counts):
        scores = calculate_binary_metrics(
            item["tp"], item["fp"], item["fn"], item["tn"], beta_value
        )
        class_metrics.append({
            "class_index": index,
            "support": item["support"],
            **scores,
        })

    correct = sum(normalized[index][index] for index in range(size))
    accuracy = correct / total

    report: Dict[str, Any] = {
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "mcc": calculate_multiclass_mcc(normalized),
        "cohen_kappa": calculate_cohen_kappa(normalized),
        "total_samples": total,
        "class_metrics": class_metrics,
        "averages": {},
    }

    for average in ("macro", "micro", "weighted"):
        report["averages"][average] = {}
        for metric in ("precision", "recall", "specificity", "f1", "fbeta"):
            values = [item[metric] for item in class_metrics]
            supports = [item["support"] for item in class_metrics]

            if average == "macro":
                result = _average_defined_values(values)
            elif average == "weighted":
                result = _weighted_average(values, supports)
            else:
                aggregate = {
                    key: sum(item[key] for item in counts)
                    for key in ("tp", "fp", "fn", "tn")
                }
                micro_metrics = calculate_binary_metrics(
                    aggregate["tp"],
                    aggregate["fp"],
                    aggregate["fn"],
                    aggregate["tn"],
                    beta_value,
                )
                result = micro_metrics[metric]

            report["averages"][average][metric] = result

    return report


def normalize_metric_name(metric: Any) -> Optional[str]:
    if not isinstance(metric, str) or not metric.strip():
        return None
    cleaned = metric.strip().lower()
    cleaned = cleaned.replace("-", "_").replace(" ", "_")
    cleaned = re.sub(r"[^a-z0-9_]+", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return METRIC_ALIASES.get(cleaned)


def read_question(message: str) -> Dict[str, Any]:
    if not isinstance(message, str) or not message.strip():
        raise ModelResponseError("The message is empty.")

    payload = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "think": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0,
            "num_predict": 128,
            "num_ctx": 2048
        
       },
        "messages": [
           {"role": "system", "content": INSTRUCTIONS},
           {"role": "user", "content": message.strip()},
    ],
}
    request = urllib.request.Request(
        OLLAMA_HOST + "/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            response_body = json.loads(response.read().decode("utf-8"))
        content = response_body["message"]["content"]
        extracted = json.loads(content)
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        UnicodeDecodeError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
    ) as error:
        raise ModelResponseError(
            "The local AI model did not return a valid response."
        ) from error

    if not isinstance(extracted, dict):
        raise ModelResponseError("The AI extraction result must be a JSON object.")
    return extracted


def _response(response_type: str, value: Optional[float], text: str) -> Dict[str, Any]:
    return {"type": response_type, "value": value, "text": text}


def _format_metric(metric: str, value: Optional[float]) -> str:
    label = metric.replace("_", " ").title()
    if value is None:
        return "{}: undefined (the denominator is zero).".format(label)
    if metric in RATIO_METRICS:
        return "{}: {:.2%} ({:.6f}).".format(label, value, value)
    return "{}: {:.6f}.".format(label, value)


def _clarify(text: str) -> Dict[str, Any]:
    return _response("clarify", None, text)


def _refuse() -> Dict[str, Any]:
    return _response(
        "refuse",
        None,
        "I only help with machine-learning classification evaluation metrics.",
    )


def _handle_single_metric(data: Dict[str, Any]) -> Dict[str, Any]:
    metric = normalize_metric_name(data.get("metric"))
    if metric is None:
        requested = data.get("metric")
        if isinstance(requested, str) and requested.strip():
            return _clarify(
                "That metric is not supported from a confusion matrix. "
                "MetricMind AI supports accuracy, precision, recall, specificity, F1, "
                "F-beta, NPV, FPR, FNR, FDR, prevalence, balanced accuracy, Jaccard, "
                "G-Mean, MCC, and Cohen's kappa. ROC-AUC, PR-AUC, log loss, and Brier "
                "score require probability scores and are not implemented."
            )
        return _clarify("Please name the classification metric you want to calculate.")

    beta = data.get("beta")
    if metric == "fbeta" and beta is None:
        return _clarify("Please provide beta, for example: calculate F-beta with beta = 2.")

    matrix = data.get("confusion_matrix")
    if matrix is not None:
        try:
            report = calculate_classification_report(matrix, 1.0 if beta is None else beta)
        except MetricInputError as error:
            return _clarify(str(error))

        if metric in ("accuracy", "error_rate", "mcc", "cohen_kappa"):
            value = report[metric]
        elif metric in AVERAGED_METRICS:
            average = data.get("average")
            if isinstance(average, str) and average.lower() in AVERAGES:
                value = report["averages"][average.lower()][metric]
            elif len(normalize_confusion_matrix(matrix)) == 2:
                value = report["class_metrics"][1][metric]
            else:
                return _clarify(
                    "For a multiclass {} score, specify macro, micro, or weighted averaging.".format(
                        metric.replace("_", " ").upper()
                    )
                )
        else:
            return _clarify(
                "For this metric with a multiclass confusion matrix, ask for accuracy, "
                "error rate, MCC, Cohen's kappa, or a macro/micro/weighted precision, "
                "recall, specificity, F1, or F-beta score."
            )
    else:
        try:
            value = calculate_single_binary_metric(
                metric,
                tp=data.get("tp"),
                fp=data.get("fp"),
                fn=data.get("fn"),
                tn=data.get("tn"),
                beta=beta,
            )
        except MetricInputError as error:
            return _clarify(str(error))

    if value is None:
        return _response(
            "answer",
            None,
            _format_metric(metric, None) + " The supplied counts make this metric undefined.",
        )

    return _response("answer", float(value), _format_metric(metric, float(value)))


def _handle_all_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    try:
        tp = validate_count(data.get("tp"), "TP")
        fp = validate_count(data.get("fp"), "FP")
        fn = validate_count(data.get("fn"), "FN")
        tn = validate_count(data.get("tn"), "TN")
        beta = 1.0 if data.get("beta") is None else validate_beta(data.get("beta"))
        metrics = calculate_binary_metrics(tp, fp, fn, tn, beta)
    except MetricInputError as error:
        return _clarify(str(error))

    lines = [
        "Binary classification metrics (TP={}, FP={}, FN={}, TN={}):".format(tp, fp, fn, tn)
    ]
    for metric in (
        "accuracy", "error_rate", "precision", "recall", "specificity", "f1",
        "fbeta", "npv", "fpr", "fnr", "fdr", "prevalence",
        "balanced_accuracy", "jaccard", "gmean", "mcc", "cohen_kappa",
    ):
        lines.append(_format_metric(metric, metrics[metric]))

    if data.get("beta") is None:
        lines.append("Note: F-beta is shown with beta = 1 because no beta value was provided.")
    else:
        lines.append("F-beta uses beta = {:.4g}.".format(beta))

    return _response("answer", None, "\n".join(lines))


def _handle_multiclass(data: Dict[str, Any]) -> Dict[str, Any]:
    matrix = data.get("confusion_matrix")
    if matrix is None:
        return _clarify(
            "Please provide a square confusion matrix. Rows must be actual classes and "
            "columns must be predicted classes."
        )

    try:
        beta = 1.0 if data.get("beta") is None else validate_beta(data.get("beta"))
        report = calculate_classification_report(matrix, beta)
    except MetricInputError as error:
        return _clarify(str(error))

    lines = [
        "Multiclass classification report (rows = actual, columns = predicted):",
        "Confusion matrix: {}".format(normalize_confusion_matrix(matrix)),
        "Total samples: {}".format(report["total_samples"]),
        _format_metric("accuracy", report["accuracy"]),
        _format_metric("error_rate", report["error_rate"]),
        _format_metric("mcc", report["mcc"]),
        _format_metric("cohen_kappa", report["cohen_kappa"]),
        "",
        "Per-class results (class numbering starts at 0):",
    ]

    for item in report["class_metrics"]:
        lines.append(
            "Class {} (support={}): Precision={}, Recall={}, Specificity={}, F1={}.".format(
                item["class_index"],
                item["support"],
                "undefined" if item["precision"] is None else "{:.4f}".format(item["precision"]),
                "undefined" if item["recall"] is None else "{:.4f}".format(item["recall"]),
                "undefined" if item["specificity"] is None else "{:.4f}".format(item["specificity"]),
                "undefined" if item["f1"] is None else "{:.4f}".format(item["f1"]),
            )
        )

    lines.extend(["", "Averaged results:"])
    for average in ("macro", "micro", "weighted"):
        scores = report["averages"][average]
        lines.append(
            "{}: Precision={}, Recall={}, Specificity={}, F1={}, F-beta={}.".format(
                average.title(),
                "undefined" if scores["precision"] is None else "{:.4f}".format(scores["precision"]),
                "undefined" if scores["recall"] is None else "{:.4f}".format(scores["recall"]),
                "undefined" if scores["specificity"] is None else "{:.4f}".format(scores["specificity"]),
                "undefined" if scores["f1"] is None else "{:.4f}".format(scores["f1"]),
                "undefined" if scores["fbeta"] is None else "{:.4f}".format(scores["fbeta"]),
            )
        )

    lines.append("F-beta uses beta = {:.4g}.".format(beta))
    lines.append("Undefined values occur when their denominator is zero.")
    return _response("answer", float(report["accuracy"]), "\n".join(lines))


def reply(message: str) -> Dict[str, Any]:
    """Process one independent user message and return type, value, and text."""
    if not isinstance(message, str) or not message.strip():
        return _clarify("Please enter a classification evaluation question.")

    # Deterministically inspect a matrix explicitly written by the user.
    # This prevents the LLM from misclassifying malformed or zero matrices.
    matrix_match = re.search(
        r"\[\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)+\]",
        message,
        re.DOTALL,
    )
    explicit_matrix = None

    if matrix_match:
        try:
            candidate = ast.literal_eval(matrix_match.group(0))
            if isinstance(candidate, (list, tuple)) and all(
                isinstance(row, (list, tuple)) for row in candidate
            ):
                explicit_matrix = candidate
                normalize_confusion_matrix(explicit_matrix)
        except MetricInputError as error:
            return _clarify(str(error))
        except (ValueError, SyntaxError):
            explicit_matrix = None

    try:
        data = read_question(message)
    except ModelResponseError:
        return _clarify(
            "I could not reach the local Qwen model. Make sure Ollama is running and "
            "qwen3.5:9b-q4_K_M is available, then try again."
        )

    topic = str(data.get("topic") or "").strip().lower()
    if topic not in ("classification_evaluation", "classification", "ml_evaluation"):
        return _refuse()

    request_type = str(data.get("request_type") or "").strip().lower()
    request_type = {
        "metric": "single_metric",
        "binary_metric": "single_metric",
        "binary_metrics": "all_metrics",
        "all_binary_metrics": "all_metrics",
        "classification_report": "multiclass_evaluation",
        "multiclass": "multiclass_evaluation",
    }.get(request_type, request_type)

    if explicit_matrix is not None:
        data = dict(data)
        data["confusion_matrix"] = explicit_matrix

        if request_type not in (
            "single_metric",
            "all_metrics",
            "multiclass_evaluation",
        ):
            request_type = "multiclass_evaluation"

    # Deterministically detect requests for one averaged metric.
    # This prevents a full classification report when only one score is requested.
    average_match = re.search(
        r"\b(macro|micro|weighted)(?:[-\s]+averaged?)?[-\s]+"
        r"(precision|recall|specificity|f1(?:[-\s]+score)?|f[-\s]?beta)\b",
        message,
        re.IGNORECASE,
    )

    if explicit_matrix is not None and average_match:
        average_name = average_match.group(1).lower()
        metric_name = average_match.group(2).lower()
        metric_name = re.sub(r"[-\s]+", "", metric_name)

        if metric_name.startswith("f1"):
            metric_name = "f1"
        elif metric_name in ("fbeta", "fb"):
            metric_name = "fbeta"

        data = dict(data)
        data["confusion_matrix"] = explicit_matrix
        data["average"] = average_name
        data["metric"] = metric_name
        request_type = "single_metric"

    if request_type == "single_metric":
        return _handle_single_metric(data)
    if request_type == "all_metrics":
        matrix = data.get("confusion_matrix")
        if matrix is not None:
            try:
                normalized = normalize_confusion_matrix(matrix)
            except MetricInputError as error:
                return _clarify(str(error))
            if len(normalized) == 2:
                data = dict(data)
                data["tn"] = normalized[0][0]
                data["fp"] = normalized[0][1]
                data["fn"] = normalized[1][0]
                data["tp"] = normalized[1][1]
                return _handle_all_metrics(data)
            return _handle_multiclass(data)
        return _handle_all_metrics(data)
    if request_type == "multiclass_evaluation":
        return _handle_multiclass(data)

    return _clarify(
        "I could not identify the request type. Ask for one metric, all binary metrics, "
        "or a multiclass classification report."
    )


def _run_terminal_chat() -> None:
    print("MetricMind AI — ML Classification Evaluation Assistant")
    print("Ask about classification metrics. Type 'exit' to quit.\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if message.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not message:
            continue

        result = reply(message)
        print("\nMetricMind AI [{}]: {}\n".format(result["type"], result["text"]))


if __name__ == "__main__":
    _run_terminal_chat()
