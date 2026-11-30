
"""
Isolation Forest experiments for AWS CloudTrail.

Includes:
1. Original Isolation Forest trained on all training records.
2. Benign-only Isolation Forest with validation calibration.

"""

import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE


def build_isolation_forest(preprocessor) -> Pipeline:
    """Create the Isolation Forest pipeline used in the notebook."""

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", IsolationForest(
            n_estimators=300,
            contamination="auto",
            max_samples="auto",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def train_original_isolation_forest(
    preprocessor,
    X_train,
    X_test,
) -> dict:
    """Train Isolation Forest using all training records."""

    model = build_isolation_forest(preprocessor)

    start_time = time.time()
    model.fit(X_train)
    training_time = time.time() - start_time

    # Higher scores represent more anomalous events.
    test_scores = -model.decision_function(X_test)

    # The original notebook uses zero as its decision threshold.
    test_predictions = (test_scores >= 0).astype(int)

    print("\nOriginal Isolation Forest trained.")
    print(f"Training time: {training_time:.4f} seconds")

    return {
        "model": model,
        "training_time": training_time,
        "test_scores": test_scores,
        "test_predictions": test_predictions,
    }


def create_stratified_validation_split(
    X_train,
    y_train,
) -> dict:
    """Create the 80:20 stratified fitting and validation split."""

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    print("Model fitting records:", len(X_fit))
    print("Validation records:", len(X_val))

    print("\nFitting label distribution:")
    print(y_fit.value_counts())

    print("\nValidation label distribution:")
    print(y_val.value_counts())

    return {
        "X_fit": X_fit,
        "X_val": X_val,
        "y_fit": y_fit,
        "y_val": y_val,
    }


def train_benign_only_isolation_forest(
    preprocessor,
    X_train,
    y_train,
    X_test,
) -> dict:
    """
    Train and calibrate the benign-only Isolation Forest.

    The validation model is fitted only on benign fitting records.
    The final test-scoring model is refitted on all benign training
    records, as in the notebook.
    """

    split = create_stratified_validation_split(
        X_train,
        y_train,
    )

    X_fit = split["X_fit"]
    X_val = split["X_val"]
    y_fit = split["y_fit"]
    y_val = split["y_val"]

    X_fit_benign = X_fit.loc[y_fit == 0].copy()

    print(
        "\nBenign records used for validation model:",
        len(X_fit_benign),
    )

    validation_model = build_isolation_forest(preprocessor)

    validation_model.fit(X_fit_benign)

    validation_scores = (
        -validation_model.decision_function(X_val)
    )

    # Final model: fit on every benign training record.
    X_train_benign = X_train.loc[y_train == 0].copy()

    print(
        "\nTotal benign training records:",
        len(X_train_benign),
    )

    final_model = build_isolation_forest(preprocessor)

    start_time = time.time()
    final_model.fit(X_train_benign)
    training_time = time.time() - start_time

    test_scores = (
        -final_model.decision_function(X_test)
    )

    print("\nBenign-only Isolation Forest trained.")
    print(f"Training time: {training_time:.4f} seconds")

    return {
        "model": final_model,
        "validation_model": validation_model,
        "training_time": training_time,
        "validation_scores": validation_scores,
        "y_validation": y_val,
        "test_scores": test_scores,
        "X_fit": X_fit,
        "X_val": X_val,
        "y_fit": y_fit,
        "y_val": y_val,
        "X_fit_benign": X_fit_benign,
        "X_train_benign": X_train_benign,
    }
