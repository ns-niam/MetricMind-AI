
from typing import Any

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from metricmind.core.exceptions import (
    ValidationError,
    MetricCalculationError,
)


SUPPORTED_PROBABILITY_METRICS = {
    "roc_auc",
    "pr_auc",
    "log_loss",
    "brier_score",
    "ece",
}


class ProbabilityEvaluationEngine:
    def _validate_inputs(
        self,
        y_true,
        y_proba,
        class_labels=None,
    ):

        if y_true is None or y_proba is None:
            raise ValidationError(
                "Both y_true and y_proba are required."
            )

        y_true = np.asarray(y_true)
        y_proba = np.asarray(y_proba, dtype=float)

        if y_true.ndim != 1:
            raise ValidationError(
                "y_true must be one-dimensional."
            )

        if y_proba.ndim != 2:
            raise ValidationError(
                "y_proba must be a two-dimensional matrix."
            )

        if len(y_true) == 0:
            raise ValidationError("Empty input is not allowed.")

        if y_proba.shape[0] != len(y_true):
            raise ValidationError(
                "Probability rows must match y_true length."
            )

        if y_proba.shape[1] < 2:
            raise ValidationError(
                "At least two probability columns are required."
            )

        if not np.all(np.isfinite(y_proba)):
            raise ValidationError(
                "Probabilities contain NaN or infinity."
            )

        if np.any(y_proba < 0) or np.any(y_proba > 1):
            raise ValidationError(
                "Probabilities must be between 0 and 1."
            )

        row_sums = y_proba.sum(axis=1)

        if not np.allclose(
            row_sums,
            1.0,
            atol=1e-6,
        ):
            raise ValidationError(
                "Each probability row must sum to 1."
            )

        if class_labels is None:
            class_labels = np.unique(y_true)

        class_labels = np.asarray(class_labels)

        if len(class_labels) != y_proba.shape[1]:
            raise ValidationError(
                "Number of class labels must match probability columns."
            )

        if len(np.unique(class_labels)) != len(class_labels):
            raise ValidationError(
                "Class labels must be unique."
            )

        if not np.all(np.isin(y_true, class_labels)):
            raise ValidationError(
                "y_true contains labels absent from class_labels."
            )

        return y_true, y_proba, class_labels

    @staticmethod
    def _calculate_ece(
        y_true,
        y_proba,
        class_labels,
        n_bins=10,
    ):
        if n_bins < 2:
            raise ValidationError(
                "n_bins must be at least 2."
            )

        predicted_indices = np.argmax(
            y_proba,
            axis=1,
        )

        confidence = np.max(
            y_proba,
            axis=1,
        )

        predicted_labels = class_labels[predicted_indices]

        correct = (
            predicted_labels == y_true
        ).astype(float)

        bin_edges = np.linspace(
            0.0,
            1.0,
            n_bins + 1,
        )

        ece = 0.0
        bin_details = []

        for i in range(n_bins):

            if i == n_bins - 1:
                mask = (
                    (confidence >= bin_edges[i])
                    & (confidence <= bin_edges[i + 1])
                )
            else:
                mask = (
                    (confidence >= bin_edges[i])
                    & (confidence < bin_edges[i + 1])
                )

            count = int(mask.sum())

            if count == 0:
                continue

            accuracy = float(correct[mask].mean())
            avg_confidence = float(confidence[mask].mean())

            contribution = (
                count / len(y_true)
            ) * abs(accuracy - avg_confidence)

            ece += contribution

            bin_details.append({
                "lower_bound": float(bin_edges[i]),
                "upper_bound": float(bin_edges[i + 1]),
                "sample_count": count,
                "accuracy": accuracy,
                "confidence": avg_confidence,
                "contribution": float(contribution),
            })

        return float(ece), bin_details

    def evaluate(
        self,
        y_true,
        y_proba,
        metrics=None,
        class_labels=None,
        averaging="macro",
        positive_label=None,
        n_bins=10,
    ) -> dict[str, Any]:

        y_true, y_proba, class_labels = self._validate_inputs(
            y_true,
            y_proba,
            class_labels,
        )

        if metrics is None:
            metrics = list(SUPPORTED_PROBABILITY_METRICS)

        if not isinstance(metrics, list):
            raise ValidationError(
                "metrics must be a list."
            )

        unknown = set(metrics) - SUPPORTED_PROBABILITY_METRICS

        if unknown:
            raise ValidationError(
                f"Unsupported metrics: {sorted(unknown)}"
            )

        if averaging not in {"macro", "weighted", "micro"}:
            raise ValidationError(
                "Probability averaging must be macro, weighted, or micro."
            )

        if len(class_labels) == 2:

            if positive_label is None:
                positive_label = class_labels[1]

            if positive_label not in class_labels:
                raise ValidationError(
                    "positive_label is not present in class_labels."
                )

        elif positive_label is not None:
            raise ValidationError(
                "positive_label is only supported for binary classification."
            )

        try:

            result = {}
            metadata = {}

            n_classes = len(class_labels)

            class_to_index = {
                label: index
                for index, label in enumerate(class_labels)
            }

            y_indices = np.asarray([
                class_to_index[label]
                for label in y_true
            ])

            y_onehot = np.eye(n_classes)[y_indices]

            if "roc_auc" in metrics:

                if n_classes == 2:

                    positive_index = class_to_index[positive_label]

                    binary_target = (
                        y_true == positive_label
                    ).astype(int)

                    if len(np.unique(binary_target)) < 2:
                        raise ValidationError(
                            "ROC-AUC requires both positive and negative samples."
                        )

                    value = roc_auc_score(
                        binary_target,
                        y_proba[:, positive_index],
                    )

                else:

                    value = roc_auc_score(
                        y_true,
                        y_proba,
                        labels=class_labels,
                        multi_class="ovr",
                        average=averaging,
                    )

                result["roc_auc"] = float(value)

            if "pr_auc" in metrics:

                if n_classes == 2:

                    positive_index = class_to_index[positive_label]

                    binary_target = (
                        y_true == positive_label
                    ).astype(int)

                    if len(np.unique(binary_target)) < 2:
                        raise ValidationError(
                            "PR-AUC requires positive and negative samples."
                        )

                    value = average_precision_score(
                        binary_target,
                        y_proba[:, positive_index],
                    )

                else:

                    per_class_ap = []

                    for index, label in enumerate(class_labels):

                        binary_target = (
                            y_true == label
                        ).astype(int)

                        if len(np.unique(binary_target)) < 2:
                            raise ValidationError(
                                f"PR-AUC undefined for class {label}."
                            )

                        per_class_ap.append(
                            average_precision_score(
                                binary_target,
                                y_proba[:, index],
                            )
                        )

                    per_class_ap = np.asarray(per_class_ap)

                    if averaging == "micro":

                        value = average_precision_score(
                            y_onehot.ravel(),
                            y_proba.ravel(),
                        )

                    elif averaging == "macro":

                        value = per_class_ap.mean()

                    else:

                        supports = y_onehot.sum(axis=0)

                        value = np.average(
                            per_class_ap,
                            weights=supports,
                        )

                result["pr_auc"] = float(value)

            if "log_loss" in metrics:

                value = log_loss(
                    y_true,
                    y_proba,
                    labels=class_labels,
                )

                result["log_loss"] = float(value)

            if "brier_score" in metrics:

                if n_classes == 2:

                    positive_index = class_to_index[positive_label]

                    binary_target = (
                        y_true == positive_label
                    ).astype(int)

                    value = brier_score_loss(
                        binary_target,
                        y_proba[:, positive_index],
                    )

                else:

                    value = np.mean(
                        np.sum(
                            (y_proba - y_onehot) ** 2,
                            axis=1,
                        )
                    )

                result["brier_score"] = float(value)

            if "ece" in metrics:

                value, bin_details = self._calculate_ece(
                    y_true,
                    y_proba,
                    class_labels,
                    n_bins=n_bins,
                )

                result["ece"] = value
                metadata["calibration_bins"] = bin_details
                metadata["ece_definition"] = (
                    "Top-label ECE using equal-width confidence bins."
                )

            return {
                "task_type": "classification",
                "sample_count": int(len(y_true)),
                "class_labels": class_labels.tolist(),
                "averaging": averaging,
                "metrics": result,
                "metadata": metadata,
            }

        except (ValidationError, MetricCalculationError):
            raise

        except Exception as exc:

            raise MetricCalculationError(
                f"Probability evaluation failed: {exc}"
            ) from exc
