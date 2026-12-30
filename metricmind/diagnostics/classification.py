
from typing import Any
from collections import Counter
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    matthews_corrcoef
)


class ClassificationDiagnosticsEngine:

    def __init__(self, confidence_threshold=0.70, uncertainty_threshold=0.60):
        self.confidence_threshold = float(confidence_threshold)
        self.uncertainty_threshold = float(uncertainty_threshold)

        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Invalid confidence threshold")

        if not 0 <= self.uncertainty_threshold <= 1:
            raise ValueError("Invalid uncertainty threshold")

    def _validate_inputs(
        self,
        y_true,
        y_pred,
        probabilities=None,
        class_labels=None,
        sample_ids=None
    ):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.ndim != 1 or y_pred.ndim != 1:
            raise ValueError("Targets and predictions must be one-dimensional")

        if len(y_true) == 0 or len(y_true) != len(y_pred):
            raise ValueError("Invalid target or prediction dimensions")

        if pd.isna(y_true).any() or pd.isna(y_pred).any():
            raise ValueError("Missing labels are not supported")

        classes = np.unique(np.concatenate([y_true, y_pred]))

        if len(classes) < 2:
            raise ValueError("At least two classes are required")

        if class_labels is not None:
            class_labels = np.asarray(class_labels)

            if len(class_labels) != len(classes):
                raise ValueError("Class label count mismatch")

            if set(class_labels.tolist()) != set(classes.tolist()):
                raise ValueError("Class labels do not match target classes")

        if probabilities is not None:
            probabilities = np.asarray(probabilities, dtype=float)

            if probabilities.ndim != 2:
                raise ValueError("Probabilities must be a two-dimensional matrix")

            if probabilities.shape != (len(y_true), len(classes)):
                raise ValueError("Probability matrix dimensions do not match")

            if not np.isfinite(probabilities).all():
                raise ValueError("Probabilities contain non-finite values")

            if np.any(probabilities < 0) or np.any(probabilities > 1):
                raise ValueError("Probabilities must be between zero and one")

            if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
                raise ValueError("Probability rows must sum to one")

        if sample_ids is not None:
            sample_ids = np.asarray(sample_ids)

            if sample_ids.ndim != 1 or len(sample_ids) != len(y_true):
                raise ValueError("Sample ID dimensions do not match")

        return y_true, y_pred, probabilities, classes, sample_ids

    def _probability_diagnostics(self, probabilities, classes, y_true, y_pred):
        if probabilities is None:
            return None

        predicted_indices = np.argmax(probabilities, axis=1)
        sorted_probabilities = np.sort(probabilities, axis=1)

        confidence = probabilities[
            np.arange(len(probabilities)),
            predicted_indices
        ]

        if probabilities.shape[1] > 1:
            margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
        else:
            margin = np.ones(len(probabilities))

        epsilon = 1e-12
        entropy = -np.sum(
            probabilities * np.log(np.clip(probabilities, epsilon, 1.0)),
            axis=1
        )

        normalized_entropy = (
            entropy / np.log(probabilities.shape[1])
            if probabilities.shape[1] > 1
            else np.zeros(len(probabilities))
        )

        correct = y_true == y_pred

        return {
            "mean_confidence": float(np.mean(confidence)),
            "median_confidence": float(np.median(confidence)),
            "mean_prediction_margin": float(np.mean(margin)),
            "mean_normalized_entropy": float(np.mean(normalized_entropy)),
            "low_confidence_count": int(
                np.sum(confidence < self.confidence_threshold)
            ),
            "uncertain_prediction_count": int(
                np.sum(normalized_entropy > self.uncertainty_threshold)
            ),
            "correct_mean_confidence": float(np.mean(confidence[correct]))
            if np.any(correct) else None,
            "incorrect_mean_confidence": float(np.mean(confidence[~correct]))
            if np.any(~correct) else None,
            "confidence_threshold": self.confidence_threshold,
            "uncertainty_threshold": self.uncertainty_threshold,
            "_confidence": confidence,
            "_margin": margin,
            "_entropy": normalized_entropy
        }

    def _class_diagnostics(self, y_true, y_pred, classes):
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=classes,
            zero_division=0
        )

        results = []

        for index, label in enumerate(classes):
            actual_mask = y_true == label
            predicted_mask = y_pred == label

            tp = int(np.sum(actual_mask & predicted_mask))
            fn = int(np.sum(actual_mask & ~predicted_mask))
            fp = int(np.sum(~actual_mask & predicted_mask))
            tn = int(len(y_true) - tp - fn - fp)

            specificity = tn / (tn + fp) if tn + fp else 0.0

            results.append({
                "class": label.item() if isinstance(label, np.generic) else label,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "specificity": float(specificity),
                "support": int(support[index]),
                "true_positive": tp,
                "false_positive": fp,
                "false_negative": fn,
                "true_negative": tn
            })

        return results

    def _error_diagnostics(self, y_true, y_pred, classes):
        error_mask = y_true != y_pred
        total_errors = int(np.sum(error_mask))

        pairs = Counter(
            (str(actual), str(predicted))
            for actual, predicted in zip(y_true[error_mask], y_pred[error_mask])
        )

        confusion_patterns = [
            {
                "actual_class": actual,
                "predicted_class": predicted,
                "count": int(count)
            }
            for (actual, predicted), count in pairs.most_common()
        ]

        class_errors = []

        for label in classes:
            actual_mask = y_true == label
            errors = int(np.sum(actual_mask & error_mask))
            support = int(np.sum(actual_mask))

            class_errors.append({
                "class": label.item() if isinstance(label, np.generic) else label,
                "errors": errors,
                "support": support,
                "error_rate": float(errors / support) if support else 0.0
            })

        return {
            "total_errors": total_errors,
            "correct_predictions": int(len(y_true) - total_errors),
            "overall_error_rate": float(total_errors / len(y_true)),
            "class_error_rates": class_errors,
            "most_common_confusion_patterns": confusion_patterns[:10]
        }

    def evaluate(
        self,
        y_true,
        y_pred,
        probabilities=None,
        class_labels=None,
        sample_ids=None,
        feature_names=None,
        feature_importance=None
    ):
        y_true, y_pred, probabilities, classes, sample_ids = (
            self._validate_inputs(
                y_true,
                y_pred,
                probabilities,
                class_labels,
                sample_ids
            )
        )

        matrix = confusion_matrix(
            y_true,
            y_pred,
            labels=classes
        )

        error_mask = y_true != y_pred
        error_indices = np.flatnonzero(error_mask)

        probability_results = self._probability_diagnostics(
            probabilities,
            classes,
            y_true,
            y_pred
        )

        error_samples = []

        for index in error_indices:
            actual = y_true[index]
            predicted = y_pred[index]

            item = {
                "index": int(index),
                "sample_id": (
                    sample_ids[index].item()
                    if sample_ids is not None and isinstance(sample_ids[index], np.generic)
                    else sample_ids[index] if sample_ids is not None else int(index)
                ),
                "actual_class": actual.item() if isinstance(actual, np.generic) else actual,
                "predicted_class": predicted.item() if isinstance(predicted, np.generic) else predicted
            }

            if probability_results is not None:
                item["prediction_confidence"] = float(
                    probability_results["_confidence"][index]
                )
                item["prediction_margin"] = float(
                    probability_results["_margin"][index]
                )
                item["normalized_entropy"] = float(
                    probability_results["_entropy"][index]
                )
                item["class_probabilities"] = {
                    str(label): float(probabilities[index, position])
                    for position, label in enumerate(classes)
                }

            error_samples.append(item)

        if probability_results is not None:
            for key in ["_confidence", "_margin", "_entropy"]:
                probability_results.pop(key, None)

        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred))
        }

        class_results = self._class_diagnostics(y_true, y_pred, classes)

        report = classification_report(
            y_true,
            y_pred,
            labels=classes,
            output_dict=True,
            zero_division=0
        )

        feature_results = []

        if feature_importance is not None:
            importance = np.asarray(feature_importance, dtype=float).reshape(-1)

            if not np.isfinite(importance).all():
                raise ValueError("Feature importance contains invalid values")

            if feature_names is not None and len(feature_names) != len(importance):
                raise ValueError("Feature names and importance dimensions do not match")

            names = (
                list(feature_names)
                if feature_names is not None
                else [f"feature_{i}" for i in range(len(importance))]
            )

            order = np.argsort(np.abs(importance))[::-1]

            feature_results = [
                {
                    "feature": str(names[index]),
                    "importance": float(importance[index]),
                    "absolute_importance": float(abs(importance[index]))
                }
                for index in order
            ]

        return {
            "dataset_summary": {
                "samples": int(len(y_true)),
                "classes": [
                    label.item() if isinstance(label, np.generic) else label
                    for label in classes
                ],
                "correct_predictions": int(np.sum(~error_mask)),
                "incorrect_predictions": int(np.sum(error_mask))
            },
            "overall_metrics": metrics,
            "confusion_matrix": matrix.tolist(),
            "class_diagnostics": class_results,
            "classification_report": report,
            "error_diagnostics": self._error_diagnostics(
                y_true,
                y_pred,
                classes
            ),
            "probability_diagnostics": probability_results,
            "misclassified_samples": error_samples,
            "feature_importance": feature_results
        }
