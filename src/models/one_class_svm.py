
"""
One-Class SVM experiment for AWS CloudTrail attack detection.
"""

import time

import numpy as np

from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.config import RANDOM_STATE
from src.evaluation.thresholds import (
    find_best_f1_threshold,
    calibrate_fixed_fpr_thresholds,
)


MAX_OCSVM_TRAIN = 5000


def build_one_class_svm(preprocessor) -> Pipeline:
    """Build the One-Class SVM pipeline using notebook settings."""

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("svd", TruncatedSVD(
            n_components=50,
            random_state=RANDOM_STATE,
        )),
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM(
            kernel="rbf",
            nu=0.05,
            gamma="scale",
            cache_size=2000,
        )),
    ])


def train_one_class_svm(
    preprocessor,
    X_train,
    y_train,
    X_test,
) -> dict:
    """
    Train One-Class SVM on benign training records.

    Uses an 80:20 stratified split. The model is trained on
    benign records from the fitting portion, with a maximum
    sample size of 5,000.
    """

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    X_benign = X_fit.loc[y_fit == 0].copy()

    if X_benign.empty:
        raise ValueError(
            "No benign records available for One-Class SVM."
        )

    if len(X_benign) > MAX_OCSVM_TRAIN:
        X_ocsvm_fit = X_benign.sample(
            n=MAX_OCSVM_TRAIN,
            random_state=RANDOM_STATE,
        )
    else:
        X_ocsvm_fit = X_benign.copy()

    print("One-Class SVM benign training records:", len(X_ocsvm_fit))
    print("Validation records:", len(X_val))

    model = build_one_class_svm(preprocessor)

    start_time = time.time()
    model.fit(X_ocsvm_fit)
    training_time = time.time() - start_time

    # Higher values represent more anomalous events.
    validation_scores = (
        -model.decision_function(X_val)
    )

    test_scores = (
        -model.decision_function(X_test)
    )

    # Calibrate thresholds only on validation data.
    f1_calibration = find_best_f1_threshold(
        y_val,
        validation_scores,
    )

    fixed_fpr_thresholds = calibrate_fixed_fpr_thresholds(
        y_val,
        validation_scores,
    )

    print("\nOne-Class SVM training completed.")
    print(f"Training time: {training_time:.2f} seconds")

    return {
        "model": model,
        "training_time": training_time,
        "X_fit": X_fit,
        "X_val": X_val,
        "y_fit": y_fit,
        "y_val": y_val,
        "X_ocsvm_fit": X_ocsvm_fit,
        "validation_scores": validation_scores,
        "test_scores": test_scores,
        "f1_threshold": f1_calibration["threshold"],
        "f1_calibration": f1_calibration,
        "fixed_fpr_thresholds": fixed_fpr_thresholds,
    }
