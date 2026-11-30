
"""
Unseen attack evaluation for AWS CloudTrail.

"""

import numpy as np
import pandas as pd

from sklearn.metrics import recall_score

from src.config import UNSEEN_ATTACKS
from src.evaluation.metrics import evaluate_model


def verify_unseen_scenarios(
    test_df: pd.DataFrame,
    unseen_attacks: list[str] = UNSEEN_ATTACKS,
) -> None:
    """Verify that every expected unseen scenario exists in test data."""

    if "attack_name" not in test_df.columns:
        raise ValueError("Test data has no attack_name column.")

    test_scenarios = set(
        test_df["attack_name"].dropna().unique()
    )

    missing = set(unseen_attacks) - test_scenarios

    print("Missing unseen scenarios:", missing)

    if missing:
        raise ValueError(
            f"Expected unseen scenarios missing from test data: "
            f"{sorted(missing)}"
        )

    print("All expected unseen scenarios are present.")


def create_unseen_evaluation_subset(
    test_df: pd.DataFrame,
    unseen_attacks: list[str] = UNSEEN_ATTACKS,
) -> dict:
    """
    Select benign events and events belonging to unseen attack scenarios.
    """

    required_columns = {"label", "attack_name"}
    missing_columns = required_columns - set(test_df.columns)

    if missing_columns:
        raise ValueError(
            f"Test data missing columns: {sorted(missing_columns)}"
        )

    verify_unseen_scenarios(test_df, unseen_attacks)

    benign_mask = (
        test_df["label"] == 0
    ).to_numpy()

    unseen_mask = (
        test_df["attack_name"].isin(unseen_attacks)
    ).to_numpy()

    unseen_evaluation_mask = benign_mask | unseen_mask

    unseen_indices = np.flatnonzero(
        unseen_evaluation_mask
    )

    unseen_test_df = test_df.iloc[unseen_indices].copy()

    unseen_y_true = (
        unseen_test_df["label"]
        .astype(int)
        .to_numpy()
    )

    print("\nUnseen evaluation records:", len(unseen_test_df))
    print("\nClass distribution:")
    print(unseen_test_df["label"].value_counts())

    return {
        "mask": unseen_evaluation_mask,
        "indices": unseen_indices,
        "dataframe": unseen_test_df,
        "y_true": unseen_y_true,
        "benign_mask": benign_mask,
        "unseen_mask": unseen_mask,
    }



def evaluate_unseen_models(
    unseen_y_true,
    unseen_indices,
    model_predictions,
    model_scores=None,
):
    """
    Evaluate models on the unseen-attack subset.

    Parameters
    ----------
    unseen_y_true : array-like
        Actual labels for the unseen evaluation subset.

    unseen_indices : array-like
        Indices identifying benign and unseen attack records
        in the complete test dataset.

    model_predictions : dict
        Dictionary mapping model names to predictions for the
        complete test dataset.

    model_scores : dict, optional
        Dictionary mapping model names to anomaly/confidence
        scores for the complete test dataset. Scores are used
        to calculate ROC-AUC and PR-AUC.
    """
    import numpy as np

    from src.evaluation.metrics import (
        evaluate_model,
        build_metrics_dataframe,
    )

    unseen_y_true = np.asarray(unseen_y_true)
    unseen_indices = np.asarray(unseen_indices, dtype=int)

    if unseen_indices.ndim != 1:
        raise ValueError("unseen_indices must be one-dimensional.")

    if len(unseen_indices) == 0:
        raise ValueError("The unseen evaluation subset is empty.")

    if len(unseen_y_true) != len(unseen_indices):
        raise ValueError(
            "unseen_y_true and unseen_indices must have equal lengths."
        )

    if np.any(unseen_indices < 0):
        raise ValueError("unseen_indices cannot contain negative values.")

    if model_scores is not None:
      missing_scores = set(model_predictions) - set(model_scores)
      extra_scores = set(model_scores) - set(model_predictions)

    if missing_scores:
        raise ValueError(
            f"Missing score arrays for models: {sorted(missing_scores)}"
        )

    if extra_scores:
        raise ValueError(
            f"Score arrays provided for unknown models: {sorted(extra_scores)}"
        )
    results = []

    for model_name, predictions in model_predictions.items():
        predictions = np.asarray(predictions)

        if predictions.ndim != 1:
            raise ValueError(
                f"Predictions for {model_name} must be one-dimensional."
            )

        if np.max(unseen_indices) >= len(predictions):
            raise ValueError(
                f"Predictions for {model_name} do not cover all "
                "unseen evaluation indices."
            )

        unseen_predictions = predictions[unseen_indices]

        unseen_scores = None

        if model_scores is not None and model_name in model_scores:
            scores = np.asarray(model_scores[model_name], dtype=float)

            if scores.ndim != 1:
                raise ValueError(
                    f"Scores for {model_name} must be one-dimensional."
                )

            if np.max(unseen_indices) >= len(scores):
                raise ValueError(
                    f"Scores for {model_name} do not cover all "
                    "unseen evaluation indices."
                )
            if len(scores) != len(predictions):
             raise ValueError(
                f"Prediction and score lengths do not match for {model_name}."
               )
            unseen_scores = scores[unseen_indices]

        result = evaluate_model(
            model_name=model_name,
            y_true=unseen_y_true,
            y_pred=unseen_predictions,
            y_score=unseen_scores,
        )

        results.append(result)

    return build_metrics_dataframe(results)



def evaluate_individual_scenarios(
    test_df: pd.DataFrame,
    model_predictions: dict,
    unseen_attacks: list[str] = UNSEEN_ATTACKS,
) -> pd.DataFrame:
    """
    Calculate detected events, missed events, and recall
    for each unseen attack scenario and model.
    """

    scenario_results = []

    for scenario in unseen_attacks:
        scenario_mask = (
            test_df["attack_name"] == scenario
        ).to_numpy()

        scenario_indices = np.flatnonzero(scenario_mask)

        actual = (
            test_df.iloc[scenario_indices]["label"]
            .astype(int)
            .to_numpy()
        )

        if len(actual) == 0:
            raise ValueError(
                f"No test records found for scenario: {scenario}"
            )

        if not np.all(actual == 1):
            raise ValueError(
                f"Scenario {scenario} contains records not labelled as attacks."
            )

        row = {
            "Attack_Scenario": scenario,
            "Total_Events": len(actual),
        }

        for model_name, predictions in model_predictions.items():
            predictions = np.asarray(predictions)

            if len(predictions) != len(test_df):
                raise ValueError(
                    f"{model_name} prediction count does not match test data."
                )

            scenario_predictions = predictions[scenario_indices]

            detected = int(
                np.sum(scenario_predictions == 1)
            )

            missed = int(
                np.sum(scenario_predictions == 0)
            )

            recall = recall_score(
                actual,
                scenario_predictions,
                zero_division=0,
            )

            row[f"{model_name}_Detected"] = detected
            row[f"{model_name}_Missed"] = missed
            row[f"{model_name}_Recall"] = recall

        scenario_results.append(row)

    scenario_df = pd.DataFrame(scenario_results)

    print("\nINDIVIDUAL UNSEEN SCENARIO RESULTS")
    print(scenario_df.to_string(index=False))

    return scenario_df
