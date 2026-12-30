
import json
import re
import math
from pathlib import Path


class EvidenceExtractor:
    def __init__(self, artifact_dir):
        self.artifact_dir = Path(artifact_dir)

    def load(self, filename):
        path = self.artifact_dir / filename
        if not path.is_file():
            raise FileNotFoundError(filename)
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def classification_diagnostics(self):
        payload = self.load("classification_diagnostics_v1.json")
        diagnostics = payload["diagnostics"]
        matrix = diagnostics["confusion_matrix"]

        if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
            raise ValueError("Expected a 2x2 confusion matrix.")

        tn, fp = matrix[0]
        fn, tp = matrix[1]

        return {
            "artifact": "classification_diagnostics_v1.json",
            "model": payload.get("model"),
            "dataset": payload.get("dataset"),
            "confusion_matrix": matrix,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "accuracy": diagnostics["overall_metrics"]["accuracy"],
            "misclassified_samples": diagnostics.get("misclassified_samples", [])
        }

    def probability_metrics(self):
        payload = self.load("classification_probability_v1.json")
        metrics = payload["metrics"]

        required = ["roc_auc", "pr_auc", "log_loss", "brier_score", "ece"]
        missing = [key for key in required if key not in metrics]

        if missing:
            raise ValueError(f"Missing probability metrics: {missing}")

        return {
            "artifact": "classification_probability_v1.json",
            "model": payload.get("model"),
            "dataset": payload.get("dataset"),
            "sample_count": payload.get("sample_count"),
            "metrics": {key: metrics[key] for key in required}
        }


class NumericalValidator:
    def validate_confusion_matrix(self, evidence):
        matrix = evidence["confusion_matrix"]
        expected = {
            "TN": matrix[0][0],
            "FP": matrix[0][1],
            "FN": matrix[1][0],
            "TP": matrix[1][1]
        }
        return {
            "passed": all(evidence[key] == value for key, value in expected.items()),
            "expected": expected
        }

    def validate_probability_metrics(self, evidence):
        metrics = evidence["metrics"]
        required = ["roc_auc", "pr_auc", "log_loss", "brier_score", "ece"]
        valid = all(
            isinstance(metrics.get(key), (int, float))
            and math.isfinite(metrics[key])
            for key in required
        )
        return {
            "passed": valid,
            "checked_metrics": required
        }

    def validate_response_numbers(self, response, expected_values):
        found = re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", response)
        observed = [float(value) for value in found]
        missing = []

        for key, expected in expected_values.items():
            target = float(expected)
            if not any(
                math.isclose(value, target, rel_tol=1e-5, abs_tol=1e-5)
                or math.isclose(value, target * 100, rel_tol=1e-5, abs_tol=1e-3)
                for value in observed
            ):
                missing.append(key)

        return {
            "passed": not missing,
            "missing_values": missing
        }


class VerifiedAnswerRenderer:
    def confusion_matrix_answer(self, evidence):
        lines = [
            "Classification diagnostics — verified artifact values",
            f"Dataset: {evidence['dataset']}",
            f"Model: {evidence['model']}",
            f"Confusion matrix: {evidence['confusion_matrix']}",
            f"TN: {evidence['TN']}",
            f"FP: {evidence['FP']}",
            f"FN: {evidence['FN']}",
            f"TP: {evidence['TP']}",
            f"Accuracy: {evidence['accuracy']:.6f}",
            "",
            "Misclassified samples:"
        ]

        for sample in evidence["misclassified_samples"]:
            lines.extend([
                f"Sample ID: {sample['sample_id']}",
                f"Actual class: {sample['actual_class']}",
                f"Predicted class: {sample['predicted_class']}",
                f"Confidence: {sample['prediction_confidence']:.6f}"
            ])

        return "\n".join(lines)

    def probability_answer(self, evidence):
        labels = {
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "log_loss": "Log Loss",
            "brier_score": "Brier Score",
            "ece": "Expected Calibration Error (ECE)"
        }

        lines = [
            "Probability metrics — verified artifact values",
            f"Dataset: {evidence['dataset']}",
            f"Model: {evidence['model']}",
            f"Sample count: {evidence['sample_count']}"
        ]

        for key, label in labels.items():
            lines.append(f"{label}: {evidence['metrics'][key]:.12f}")

        return "\n".join(lines)
