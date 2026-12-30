
from typing import Any

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from metricmind.core.exceptions import (
    MetricCalculationError,
    ValidationError,
)


class ThresholdEvaluationEngine:

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    @staticmethod
    def _validate_inputs(
        y_true,
        positive_probabilities,
        positive_label=None,
        class_labels=None,
    ):

        if y_true is None or positive_probabilities is None:
            raise ValidationError(
                "y_true and positive_probabilities are required."
            )

        y_true = np.asarray(y_true)
        probabilities = np.asarray(
            positive_probabilities,
            dtype=np.float64,
        )

        if y_true.ndim != 1 or probabilities.ndim != 1:
            raise ValidationError(
                "Inputs must be one-dimensional."
            )

        if len(y_true) == 0 or len(y_true) != len(probabilities):
            raise ValidationError(
                "Input arrays must be non-empty and have equal lengths."
            )

        if not np.all(np.isfinite(probabilities)):
            raise ValidationError(
                "Probabilities must be finite."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValidationError(
                "Probabilities must be within [0, 1]."
            )

        labels = np.unique(y_true)

        if len(labels) != 2:
            raise ValidationError(
                "Binary classification requires exactly two observed classes."
            )

        if class_labels is not None:
            class_labels = np.asarray(class_labels)

            if len(class_labels) != 2:
                raise ValidationError(
                    "class_labels must contain exactly two labels."
                )

            if set(class_labels.tolist()) != set(labels.tolist()):
                raise ValidationError(
                    "class_labels do not match observed target classes."
                )

        if positive_label is None:
            positive_label = labels[1]

        if positive_label not in labels:
            raise ValidationError(
                "positive_label does not exist in y_true."
            )

        negative_label = labels[labels != positive_label][0]

        binary_target = (
            y_true == positive_label
        ).astype(np.int8)

        if len(np.unique(binary_target)) != 2:
            raise ValidationError(
                "Both positive and negative samples are required."
            )

        return (
            y_true,
            binary_target,
            probabilities,
            positive_label,
            negative_label,
        )

    @staticmethod
    def _calculate_metrics(
        binary_target,
        probabilities,
        threshold,
    ):

        predicted = (
            probabilities >= threshold
        ).astype(np.int8)

        tn, fp, fn, tp = confusion_matrix(
            binary_target,
            predicted,
            labels=[0, 1],
        ).ravel()

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        specificity = (
            tn / (tn + fp)
            if tn + fp > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        accuracy = (
            (tp + tn) / (tp + tn + fp + fn)
        )

        balanced_accuracy = (
            recall + specificity
        ) / 2

        youden_j = recall + specificity - 1

        mcc = matthews_corrcoef(
            binary_target,
            predicted,
        )

        return {
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "f1": float(f1),
            "balanced_accuracy": float(balanced_accuracy),
            "youden_j": float(youden_j),
            "mcc": float(mcc),
            "confusion_matrix": [
                [int(tn), int(fp)],
                [int(fn), int(tp)],
            ],
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }

    def evaluate_threshold(
        self,
        y_true,
        positive_probabilities,
        threshold=0.5,
        positive_label=None,
        class_labels=None,
    ):

        if not isinstance(threshold, (int, float)):
            raise ValidationError(
                "threshold must be numeric."
            )

        if not 0 <= threshold <= 1:
            raise ValidationError(
                "threshold must be within [0, 1]."
            )

        (
            y_true,
            binary_target,
            probabilities,
            positive_label,
            negative_label,
        ) = self._validate_inputs(
            y_true,
            positive_probabilities,
            positive_label,
            class_labels,
        )

        try:

            metrics = self._calculate_metrics(
                binary_target,
                probabilities,
                float(threshold),
            )

            return {
                "task_type": "binary_classification",
                "sample_count": int(len(y_true)),
                "positive_label": positive_label.item()
                if isinstance(positive_label, np.generic)
                else positive_label,
                "negative_label": negative_label.item()
                if isinstance(negative_label, np.generic)
                else negative_label,
                "metrics": metrics,
            }

        except ValidationError:
            raise

        except Exception as exc:
            raise MetricCalculationError(
                f"Threshold evaluation failed: {exc}"
            ) from exc

    def optimize_threshold(
        self,
        y_true,
        positive_probabilities,
        objective="f1",
        positive_label=None,
        class_labels=None,
        thresholds=None,
    ):

        valid_objectives = {
            "f1",
            "balanced_accuracy",
            "youden_j",
            "mcc",
        }

        if objective not in valid_objectives:
            raise ValidationError(
                f"Unsupported threshold objective: {objective}"
            )

        (
            y_true,
            binary_target,
            probabilities,
            positive_label,
            negative_label,
        ) = self._validate_inputs(
            y_true,
            positive_probabilities,
            positive_label,
            class_labels,
        )

        if thresholds is None:
            thresholds = np.linspace(
                0.0,
                1.0,
                1001,
            )
        else:
            thresholds = np.asarray(
                thresholds,
                dtype=np.float64,
            )

            if thresholds.ndim != 1 or len(thresholds) == 0:
                raise ValidationError(
                    "thresholds must be a non-empty one-dimensional array."
                )

            if not np.all(np.isfinite(thresholds)):
                raise ValidationError(
                    "Threshold candidates must be finite."
                )

            if np.any(thresholds < 0) or np.any(thresholds > 1):
                raise ValidationError(
                    "Threshold candidates must be within [0, 1]."
                )

            thresholds = np.unique(thresholds)

        try:

            candidates = []

            for threshold in thresholds:

                metrics = self._calculate_metrics(
                    binary_target,
                    probabilities,
                    float(threshold),
                )

                candidates.append(metrics)

            best = max(
                candidates,
                key=lambda item: (
                    item[objective],
                    item["threshold"],
                ),
            )

            return {
                "objective": objective,
                "optimal_threshold": best["threshold"],
                "optimal_score": best[objective],
                "optimal_metrics": best,
                "candidate_count": int(len(thresholds)),
                "threshold_results": candidates,
            }

        except Exception as exc:

            if isinstance(exc, ValidationError):
                raise

            raise MetricCalculationError(
                f"Threshold optimization failed: {exc}"
            ) from exc

    def calculate_curves(
        self,
        y_true,
        positive_probabilities,
        positive_label=None,
        class_labels=None,
    ):

        (
            y_true,
            binary_target,
            probabilities,
            positive_label,
            negative_label,
        ) = self._validate_inputs(
            y_true,
            positive_probabilities,
            positive_label,
            class_labels,
        )

        try:

            fpr, tpr, roc_thresholds = roc_curve(
                binary_target,
                probabilities,
            )

            precision, recall, pr_thresholds = precision_recall_curve(
                binary_target,
                probabilities,
            )

            return {
                "roc": {
                    "false_positive_rate": fpr.tolist(),
                    "true_positive_rate": tpr.tolist(),
                    "thresholds": roc_thresholds.tolist(),
                    "auc": float(
                        roc_auc_score(
                            binary_target,
                            probabilities,
                        )
                    ),
                },
                "precision_recall": {
                    "precision": precision.tolist(),
                    "recall": recall.tolist(),
                    "thresholds": pr_thresholds.tolist(),
                    "average_precision": float(
                        average_precision_score(
                            binary_target,
                            probabilities,
                        )
                    ),
                },
            }

        except Exception as exc:

            raise MetricCalculationError(
                f"Curve calculation failed: {exc}"
            ) from exc

    def bootstrap_confidence_intervals(
        self,
        y_true,
        positive_probabilities,
        threshold=0.5,
        positive_label=None,
        class_labels=None,
        n_bootstrap=2000,
        confidence_level=0.95,
    ):

        if not isinstance(n_bootstrap, int) or n_bootstrap < 100:
            raise ValidationError(
                "n_bootstrap must be an integer of at least 100."
            )

        if not 0 < confidence_level < 1:
            raise ValidationError(
                "confidence_level must be between 0 and 1."
            )

        (
            y_true,
            binary_target,
            probabilities,
            positive_label,
            negative_label,
        ) = self._validate_inputs(
            y_true,
            positive_probabilities,
            positive_label,
            class_labels,
        )

        point_estimates = self._calculate_metrics(
            binary_target,
            probabilities,
            threshold,
        )

        point_estimates["roc_auc"] = float(
            roc_auc_score(
                binary_target,
                probabilities,
            )
        )

        point_estimates["average_precision"] = float(
            average_precision_score(
                binary_target,
                probabilities,
            )
        )

        rng = np.random.default_rng(self.random_state)

        negative_indices = np.flatnonzero(binary_target == 0)
        positive_indices = np.flatnonzero(binary_target == 1)

        bootstrap_values = {
            metric: []
            for metric in [
                "accuracy",
                "precision",
                "recall",
                "specificity",
                "f1",
                "balanced_accuracy",
                "youden_j",
                "mcc",
                "roc_auc",
                "average_precision",
            ]
        }

        for _ in range(n_bootstrap):

            sampled_negative = rng.choice(
                negative_indices,
                size=len(negative_indices),
                replace=True,
            )

            sampled_positive = rng.choice(
                positive_indices,
                size=len(positive_indices),
                replace=True,
            )

            indices = np.concatenate([
                sampled_negative,
                sampled_positive,
            ])

            rng.shuffle(indices)

            sample_target = binary_target[indices]
            sample_probabilities = probabilities[indices]

            metrics = self._calculate_metrics(
                sample_target,
                sample_probabilities,
                threshold,
            )

            metrics["roc_auc"] = roc_auc_score(
                sample_target,
                sample_probabilities,
            )

            metrics["average_precision"] = average_precision_score(
                sample_target,
                sample_probabilities,
            )

            for metric in bootstrap_values:
                bootstrap_values[metric].append(
                    float(metrics[metric])
                )

        alpha = 1 - confidence_level

        intervals = {}

        for metric, values in bootstrap_values.items():

            lower = np.quantile(
                values,
                alpha / 2,
            )

            upper = np.quantile(
                values,
                1 - alpha / 2,
            )

            intervals[metric] = {
                "estimate": float(point_estimates[metric]),
                "lower": float(lower),
                "upper": float(upper),
                "confidence_level": float(confidence_level),
                "bootstrap_samples": int(n_bootstrap),
            }

        return {
            "method": "stratified_percentile_bootstrap",
            "random_state": self.random_state,
            "sample_count": int(len(y_true)),
            "threshold": float(threshold),
            "confidence_intervals": intervals,
        }
