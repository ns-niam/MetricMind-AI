
from typing import Any

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    fbeta_score,
)

from metricmind.core.exceptions import (
    ValidationError,
    MetricCalculationError,
)


SUPPORTED_METRICS = {
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "f_beta",
    "specificity",
    "mcc",
    "cohen_kappa",
}


class ClassificationEngine:

    def _validate_inputs(self, y_true, y_pred):

        if y_true is None or y_pred is None:
            raise ValidationError(
                "Both y_true and y_pred are required."
            )

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if y_true.ndim != 1 or y_pred.ndim != 1:
            raise ValidationError(
                "Inputs must be one-dimensional."
            )

        if len(y_true) == 0 or len(y_pred) == 0:
            raise ValidationError(
                "Input arrays cannot be empty."
            )

        if len(y_true) != len(y_pred):
            raise ValidationError(
                "Input lengths must match."
            )

        if np.any(y_true == None) or np.any(y_pred == None):
            raise ValidationError(
                "Missing values are not allowed."
            )

        labels = np.unique(
            np.concatenate([y_true, y_pred])
        )

        if len(labels) < 2:
            raise ValidationError(
                "At least two classes are required."
            )

        return y_true, y_pred, labels

    def evaluate(
        self,
        y_true,
        y_pred,
        metrics=None,
        averaging="weighted",
        beta=1.0,
    ) -> dict[str, Any]:

        y_true, y_pred, labels = self._validate_inputs(
            y_true,
            y_pred,
        )

        if metrics is None:
            metrics = list(SUPPORTED_METRICS - {"f_beta"})

        if not isinstance(metrics, list):
            raise ValidationError(
                "metrics must be a list."
            )

        unknown = set(metrics) - SUPPORTED_METRICS

        if unknown:
            raise ValidationError(
                f"Unsupported metrics: {sorted(unknown)}"
            )

        if averaging not in {
            "binary",
            "micro",
            "macro",
            "weighted",
        }:
            raise ValidationError(
                f"Unsupported averaging: {averaging}"
            )

        if beta <= 0:
            raise ValidationError(
                "beta must be positive."
            )

        if averaging == "binary" and len(labels) != 2:
            raise ValidationError(
                "Binary averaging requires exactly two classes."
            )

        positive_label = labels[1] if averaging == "binary" else None

        try:

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
            )

            result = {}

            for metric in metrics:

                if metric == "accuracy":
                    value = accuracy_score(y_true, y_pred)

                elif metric == "balanced_accuracy":
                    value = balanced_accuracy_score(
                        y_true, y_pred
                    )

                elif metric == "precision":
                    value = precision_score(
                        y_true,
                        y_pred,
                        average=averaging,
                        pos_label=positive_label,
                        zero_division=0,
                    )

                elif metric == "recall":
                    value = recall_score(
                        y_true,
                        y_pred,
                        average=averaging,
                        pos_label=positive_label,
                        zero_division=0,
                    )

                elif metric == "f1":
                    value = f1_score(
                        y_true,
                        y_pred,
                        average=averaging,
                        pos_label=positive_label,
                        zero_division=0,
                    )

                elif metric == "f_beta":
                    value = fbeta_score(
                        y_true,
                        y_pred,
                        beta=beta,
                        average=averaging,
                        pos_label=positive_label,
                        zero_division=0,
                    )

                elif metric == "specificity":

                    total = cm.sum()
                    tp = np.diag(cm)

                    fp = cm.sum(axis=0) - tp
                    fn = cm.sum(axis=1) - tp
                    tn = total - tp - fp - fn

                    denominators = tn + fp

                    per_class = np.divide(
                        tn,
                        denominators,
                        out=np.zeros_like(
                            tn, dtype=float
                        ),
                        where=denominators != 0,
                    )

                    if averaging == "binary":
                        value = per_class[1]

                    elif averaging == "micro":
                        micro_tn = tn.sum()
                        micro_fp = fp.sum()

                        denominator = micro_tn + micro_fp

                        value = (
                            micro_tn / denominator
                            if denominator > 0
                            else 0.0
                        )

                    elif averaging == "macro":
                        value = per_class.mean()

                    else:
                        supports = cm.sum(axis=1)

                        value = np.average(
                            per_class,
                            weights=supports,
                        )

                elif metric == "mcc":
                    value = matthews_corrcoef(
                        y_true, y_pred
                    )

                elif metric == "cohen_kappa":
                    value = cohen_kappa_score(
                        y_true, y_pred
                    )

                result[metric] = float(value)

            return {
                "task_type": "classification",
                "sample_count": int(len(y_true)),
                "class_labels": labels.tolist(),
                "averaging": averaging,
                "confusion_matrix": cm.tolist(),
                "metrics": result,
            }

        except (ValidationError, MetricCalculationError):
            raise

        except Exception as exc:
            raise MetricCalculationError(
                f"Classification evaluation failed: {exc}"
            ) from exc
