
"""
Evaluation metrics for binary AWS CloudTrail attack detection.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


def _validate_binary_array(values, name: str) -> np.ndarray:
    """
    Validate that an input is a one-dimensional binary array.
    Returns an integer NumPy array.
    """

    array = np.asarray(values)

    if array.ndim != 1:
        raise ValueError(
            f"{name} must be a one-dimensional array."
        )

    if len(array) == 0:
        raise ValueError(
            f"{name} cannot be empty."
        )

    if not np.all(np.isin(array, [0, 1])):
        raise ValueError(
            f"{name} must contain only binary values (0 and 1)."
        )

    return array.astype(int)


def _validate_scores(
    y_score,
    expected_length: int,
) -> np.ndarray:
    """
    Validate continuous prediction scores.

    Higher scores should represent a greater likelihood
    of the positive class (malicious activity).
    """

    try:
        scores = np.asarray(y_score, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "y_score must contain numeric values."
        ) from exc

    if scores.ndim != 1:
        raise ValueError(
            "y_score must be a one-dimensional array."
        )

    if len(scores) != expected_length:
        raise ValueError(
            "y_score and y_true must have equal lengths."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "y_score contains NaN or infinite values."
        )

    return scores


def evaluate_model(
    model_name: str,
    y_true,
    y_pred,
    y_score=None,
    training_time=None,
) -> dict:
    """
    Calculate classification and anomaly-detection metrics.

    Positive class:
        1 = Malicious event

    Negative class:
        0 = Benign event

    PR_AUC:
        Calculated using Average Precision (AP), not
        trapezoidal integration of the precision-recall curve.
    """

    # 1. Validate actual labels and predicted labels.
    y_true = _validate_binary_array(
        y_true,
        "y_true",
    )

    y_pred = _validate_binary_array(
        y_pred,
        "y_pred",
    )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have equal lengths."
        )

    # 2. Validate optional prediction scores.
    scores = None

    if y_score is not None:
        scores = _validate_scores(
            y_score,
            len(y_true),
        )

    # 3. Calculate confusion matrix.
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    # 4. Calculate classification metrics.
    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    # 5. Calculate False Positive Rate.
    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    # 6. Calculate ranking metrics when scores are available.
    roc_auc = np.nan
    pr_auc = np.nan

    if scores is not None and len(np.unique(y_true)) == 2:

        roc_auc = roc_auc_score(
            y_true,
            scores,
        )

        # Average Precision (AP).
        pr_auc = average_precision_score(
            y_true,
            scores,
        )

    # 7. Return the original metric columns.
    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "FPR": fpr,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Training_Time": training_time,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def build_metrics_dataframe(
    results: list[dict],
) -> pd.DataFrame:
    """
    Convert evaluation result dictionaries into a DataFrame.
    """

    if not results:
        raise ValueError(
            "No evaluation results were supplied."
        )

    if not all(isinstance(item, dict) for item in results):
        raise TypeError(
            "Every evaluation result must be a dictionary."
        )

    return pd.DataFrame(results)
