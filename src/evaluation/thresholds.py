
"""
Validation-based threshold calibration.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import evaluate_model


TARGET_FPRS = [0.01, 0.02, 0.05, 0.10]


def find_best_f1_threshold(
    y_validation,
    validation_scores,
) -> dict:
    """Select the threshold with the highest validation F1-score."""

    y_validation = np.asarray(y_validation)
    validation_scores = np.asarray(validation_scores)

    if len(y_validation) != len(validation_scores):
        raise ValueError(
            "Validation labels and scores must have equal lengths."
        )

    if len(y_validation) == 0:
        raise ValueError("Validation data cannot be empty.")

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        validation_scores,
    )

    if len(thresholds) == 0:
        raise ValueError(
            "Unable to calculate thresholds from validation data."
        )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_index = int(np.argmax(f1_scores))

    best_threshold = float(thresholds[best_index])

    print("\nF1 threshold calibration")
    print("Best threshold:", best_threshold)
    print("Validation precision:", precision[best_index])
    print("Validation recall:", recall[best_index])
    print("Validation F1:", f1_scores[best_index])

    return {
        "threshold": best_threshold,
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_scores[best_index]),
    }


def calibrate_fixed_fpr_thresholds(
    y_validation,
    validation_scores,
    target_fprs: list[float] = TARGET_FPRS,
) -> dict:
    """
    Calculate anomaly-score thresholds using benign validation events.

    The quantile method follows the notebook's method='higher'
    configuration.
    """

    y_validation = np.asarray(y_validation)
    validation_scores = np.asarray(validation_scores)

    if len(y_validation) != len(validation_scores):
        raise ValueError(
            "Validation labels and scores must have equal lengths."
        )

    benign_mask = y_validation == 0
    benign_scores = validation_scores[benign_mask]

    if len(benign_scores) == 0:
        raise ValueError(
            "No benign validation records available for calibration."
        )

    thresholds = {}

    print("\nFixed-FPR threshold calibration")

    for target_fpr in target_fprs:
        if not 0 < target_fpr < 1:
            raise ValueError(
                f"Invalid target FPR: {target_fpr}"
            )

        threshold = float(
            np.quantile(
                benign_scores,
                1 - target_fpr,
                method="higher",
            )
        )

        thresholds[target_fpr] = threshold

        print(
            f"Target FPR: {target_fpr:.0%} | "
            f"Threshold: {threshold:.6f}"
        )

    return thresholds


def evaluate_f1_threshold(
    y_validation,
    validation_scores,
    threshold: float,
    model_name: str = "Benign IF - F1 Threshold",
) -> dict:
    """Evaluate the F1-selected threshold on validation data."""

    predictions = (
        np.asarray(validation_scores) >= threshold
    ).astype(int)

    return evaluate_model(
        model_name,
        y_validation,
        predictions,
        validation_scores,
    )


def evaluate_fixed_fpr_thresholds(
    y_validation,
    validation_scores,
    thresholds: dict,
) -> pd.DataFrame:
    """Evaluate every fixed-FPR threshold on validation data."""

    results = []

    for target_fpr, threshold in thresholds.items():
        predictions = (
            np.asarray(validation_scores) >= threshold
        ).astype(int)

        result = evaluate_model(
            f"Benign IF - Target FPR {target_fpr:.0%}",
            y_validation,
            predictions,
            validation_scores,
        )

        result["Target_FPR"] = target_fpr
        result["Threshold"] = threshold

        results.append(result)

    return pd.DataFrame(results)
