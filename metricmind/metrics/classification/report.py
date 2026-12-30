
from sklearn.metrics import classification_report

from metricmind.core.exceptions import ValidationError


def generate_classification_report(y_true, y_pred):

    if y_true is None or y_pred is None:
        raise ValidationError(
            "Both y_true and y_pred are required."
        )

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    return report
