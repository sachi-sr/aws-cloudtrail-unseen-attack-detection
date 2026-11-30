
"""
Evaluation metrics for binary CloudTrail attack detection.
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


def evaluate_model(
    model_name: str,
    y_true,
    y_pred,
    y_score=None,
    training_time=None,
) -> dict:
    """Calculate classification and anomaly-detection metrics."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(y_true, y_pred)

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

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    roc_auc = np.nan
    pr_auc = np.nan

    if y_score is not None:
        y_score = np.asarray(y_score)

        if len(y_score) != len(y_true):
            raise ValueError(
                "y_score and y_true must have equal lengths."
            )

        # AUC requires both classes to be present.
        if len(np.unique(y_true)) == 2:
            roc_auc = roc_auc_score(y_true, y_score)
            pr_auc = average_precision_score(y_true, y_score)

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


def build_metrics_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert a list of metric dictionaries into a DataFrame."""

    if not results:
        raise ValueError("No evaluation results were supplied.")

    return pd.DataFrame(results)
