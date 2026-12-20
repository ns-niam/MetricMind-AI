import ast, json, math, os, re, urllib.error, urllib.request
MODEL, HOST, TIMEOUT = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M"), os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/"), None
PROMPT = 'You extract information for a machine-learning classification evaluation chatbot. The Python program performs every calculation. Never calculate or invent values. Return one JSON object with keys topic (classification or other), mode (single_metric, all_binary_metrics, matrix_report, or other), metric (accuracy, precision, recall, specificity, f1, fbeta, or null), average (macro, micro, weighted, or null), beta, tp, fp, fn, tn, and matrix. Use single_metric for one requested score, all_binary_metrics for all binary scores, and matrix_report for a class report from a confusion matrix. For matrices, copy every number exactly. Rows are actual classes and columns are predicted classes. For a 2x2 matrix ordered [[TN, FP], [FN, TP]], class 1 is positive. Extract only values stated by the user. Missing values must be null. Do not calculate. Understand PPV as precision, sensitivity or TPR as recall, TNR as specificity, and F1-score as F1. Requests outside classification metrics use topic other and mode other. Return JSON only.'
ALIASES = {
    "acc": "accuracy", "accuracy": "accuracy", "precision": "precision",
    "ppv": "precision", "positive predictive value": "precision",
    "recall": "recall", "sensitivity": "recall", "tpr": "recall",
    "specificity": "specificity", "tnr": "specificity",
    "f1": "f1", "f1 score": "f1", "f1-score": "f1",
    "fbeta": "fbeta", "f-beta": "fbeta", "f beta": "fbeta"
}
class InputError(ValueError): pass
def result(kind, value, text): return {"type": kind, "value": value, "text": text}
def clarify(message): return result("clarify", None, message)
def divide(a, b): return None if b == 0 else a / b
def count(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError("{} must be a whole number.".format(name))
    if not math.isfinite(float(value)) or int(value) != value or value < 0:
        raise InputError("{} must be a non-negative whole number.".format(name))
    return int(value)
def positive_beta(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError("Please provide a positive beta value for F-beta.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise InputError("Beta must be a positive number.")
    return value
def binary_metrics(tp, fp, fn, tn, beta=1.0):
    tp, fp, fn, tn = (count(v, n) for v, n in ((tp, "TP"), (fp, "FP"), (fn, "FN"), (tn, "TN")))
    beta = positive_beta(beta)
    total = tp + fp + fn + tn
    if total == 0:
        raise InputError("The total number of observations cannot be zero.")
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    f1 = divide(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    b2 = beta * beta
    fbeta = divide((1 + b2) * precision * recall, b2 * precision + recall) if precision is not None and recall is not None else None
    return {"accuracy": (tp + tn) / total, "precision": precision, "recall": recall, "specificity": specificity, "f1": f1, "fbeta": fbeta}
def single_binary_metric(metric, data):
    needed = {"accuracy": ("tp", "fp", "fn", "tn"), "precision": ("tp", "fp"), "recall": ("tp", "fn"), "specificity": ("tn", "fp"), "f1": ("tp", "fp", "fn"), "fbeta": ("tp", "fp", "fn")}[metric]
    values = {key: count(data.get(key), key.upper()) for key in needed}
    tp, fp, fn, tn = (values.get(key, 0) for key in ("tp", "fp", "fn", "tn"))
    if metric == "accuracy":
        total = tp + fp + fn + tn
        if total == 0:
            raise InputError("The total number of observations cannot be zero.")
        return (tp + tn) / total
    if metric == "precision":
        return divide(tp, tp + fp)
    if metric == "recall":
        return divide(tp, tp + fn)
    if metric == "specificity":
        return divide(tn, tn + fp)
    precision, recall = divide(tp, tp + fp), divide(tp, tp + fn)
    beta = positive_beta(data.get("beta")) if metric == "fbeta" else 1.0
    if precision is None or recall is None:
        return None
    b2 = beta * beta
    return divide((1 + b2) * precision * recall, b2 * precision + recall)
def average(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
def matrix_report(matrix):
    if not isinstance(matrix, (list, tuple)) or len(matrix) < 2:
        raise InputError("A confusion matrix must be a square matrix with at least two classes.")
    size = len(matrix)
    rows = []
    for i, row in enumerate(matrix):
        if not isinstance(row, (list, tuple)) or len(row) != size:
            raise InputError("The confusion matrix must be square (same rows and columns).")
        rows.append([count(v, "Matrix value") for v in row])
    total = sum(sum(row) for row in rows)
    if total == 0:
        raise InputError("The confusion matrix cannot contain only zeros.")
    row_sum = [sum(row) for row in rows]
    col_sum = [sum(rows[i][j] for i in range(size)) for j in range(size)]
    classes = []
    for i in range(size):
        tp = rows[i][i]
        fp = col_sum[i] - tp
        fn = row_sum[i] - tp
        precision = divide(tp, tp + fp)
        recall = divide(tp, tp + fn)
        f1 = divide(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
        classes.append({"precision": precision, "recall": recall, "f1": f1, "support": row_sum[i]})
    correct = sum(rows[i][i] for i in range(size))
    micro = correct / total
    averages = {
        "macro": {key: average([c[key] for c in classes]) for key in ("precision", "recall", "f1")},
        "micro": {key: micro for key in ("precision", "recall", "f1")},
        "weighted": {key: divide(sum((c[key] or 0) * c["support"] for c in classes), total) for key in ("precision", "recall", "f1")}
    }
    return {"accuracy": micro, "classes": classes, "averages": averages, "total": total}
def read_question(message):
    body = {"model": MODEL, "stream": False, "format": "json", "think": False, "options": {"temperature": 0}, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": message}]}
    request = urllib.request.Request(HOST + "/api/chat", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
        extracted = json.loads(data["message"]["content"])
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("The local Qwen model is unavailable or returned invalid JSON.") from error
    if not isinstance(extracted, dict):
        raise RuntimeError("The model response must be a JSON object.")
    return extracted
def reply(message):
    if not isinstance(message, str) or not message.strip():
        return clarify("Please enter a classification evaluation question.")
    explicit_matrix = None
    match = re.search(r"\[\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)+\]", message, re.S)
    if match:
        try:
            candidate = ast.literal_eval(match.group(0))
            if isinstance(candidate, (list, tuple)) and all(isinstance(row, (list, tuple)) for row in candidate):
                explicit_matrix = candidate
                matrix_report(explicit_matrix)
        except InputError as error:
            return clarify(str(error))
        except (ValueError, SyntaxError, TypeError) as error:
            return clarify(str(error))
    lower_message = message.lower()

    if explicit_matrix is None:
        recall_request = re.search(r"\b(recall|sensitivity|tpr)\b", lower_message)
        if recall_request:
            has_fn = re.search(
                r"\bfn\s*(?:is\s*)?[:=]?\s*\d+\b"
                r"|\b\d+\s*fn\b"
                r"|false negatives?\s*(?:is\s*)?[:=]?\s*\d+\b"
                r"|\b\d+\s*false negatives?\b",
                lower_message
            )
            if not has_fn:
                return clarify("Please provide the FN (False Negative) value to calculate recall.")

        report_request = re.search(
            r"\b(?:multiclass|multi-class)\b.*\breport\b"
            r"|\bclassification\s+report\b",
            lower_message
        )
        if report_request:
            return clarify("Please provide a square confusion matrix to generate a multiclass classification report.")

    try:
        data = read_question(message)
    except RuntimeError:
        return clarify("I could not reach the local Qwen model. Start Ollama and check the required model.")
    if data.get("topic") != "classification":
        return result("refuse", None, "I only help with classification evaluation metrics.")
    if explicit_matrix is not None:
        data["matrix"] = explicit_matrix
    mode = str(data.get("mode") or "other").lower()
    metric = ALIASES.get(str(data.get("metric") or "").lower())
    try:
        if mode == "single_metric":
            if metric is None:
                return clarify("Please name one supported metric: accuracy, precision, recall, specificity, F1, or F-beta.")
            if metric == "fbeta" and data.get("beta") is None:
                return clarify("Please provide a positive beta value for F-beta.")
            if data.get("matrix") is not None:
                report = matrix_report(data["matrix"])
                if metric == "accuracy":
                    value = report["accuracy"]
                elif metric in ("precision", "recall", "f1"):
                    avg = str(data.get("average") or "").lower()
                    if avg in report["averages"]:
                        value = report["averages"][avg][metric]
                    elif len(report["classes"]) == 2:
                        value = report["classes"][1][metric]
                    else:
                        return clarify("For a multiclass score, specify macro, micro, or weighted averaging.")
                else:
                    return clarify("F-beta requires TP, FP, FN and a beta value, or ask for a supported matrix score.")
            else:
                value = single_binary_metric(metric, data)
            label = metric.upper() if metric in ("f1", "fbeta") else metric.title()
            return result("answer", value, "{}: {}".format(label, "undefined (zero denominator)" if value is None else "{:.2%}".format(value)))
        if mode == "all_binary_metrics":
            if data.get("matrix") is not None:
                matrix = matrix_report(data["matrix"])
                if len(data["matrix"]) != 2:
                    return clarify("All binary metrics require TP, FP, FN and TN or a 2x2 confusion matrix.")
                tn, fp = data["matrix"][0]
                fn, tp = data["matrix"][1]
                scores = binary_metrics(tp, fp, fn, tn, 1.0 if data.get("beta") is None else data.get("beta"))
            else:
                scores = binary_metrics(data.get("tp"), data.get("fp"), data.get("fn"), data.get("tn"), 1.0 if data.get("beta") is None else data.get("beta"))
            lines = ["Binary classification metrics:"]
            for key, value in scores.items():
                lines.append("{}: {}".format(key.upper() if key in ("f1", "fbeta") else key.title(), "undefined" if value is None else "{:.2%}".format(value)))
            return result("answer", scores["accuracy"], "\n".join(lines))
        if mode == "matrix_report":
            report = matrix_report(data.get("matrix"))
            lines = ["Confusion matrix report (rows = actual, columns = predicted):", "Total samples: {}".format(report["total"]), "Accuracy: {:.2%}".format(report["accuracy"])]
            for i, item in enumerate(report["classes"]):
                lines.append("Class {} (support={}): precision={}, recall={}, F1={}".format(i, item["support"], "undefined" if item["precision"] is None else "{:.2%}".format(item["precision"]), "undefined" if item["recall"] is None else "{:.2%}".format(item["recall"]), "undefined" if item["f1"] is None else "{:.2%}".format(item["f1"])))
            for avg, values in report["averages"].items():
                lines.append("{} average: precision={}, recall={}, F1={}".format(avg.title(), *("undefined" if values[k] is None else "{:.2%}".format(values[k]) for k in ("precision", "recall", "f1"))))
            return result("answer", report["accuracy"], "\n".join(lines))
        return clarify("Ask for one metric, all binary metrics, or a confusion matrix report.")
    except InputError as error:
        return clarify(str(error))
def run_chat():
    print("MetricMind AI — Classification Evaluation Assistant")
    print("Ask a question, or type exit to stop.\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if message.lower() in ("exit", "quit"):
            print("Goodbye.")
            break
        if message:
            answer = reply(message)
            print("\n{}: {}\n".format(answer["type"].upper(), answer["text"]))
if __name__ == "__main__": run_chat()
