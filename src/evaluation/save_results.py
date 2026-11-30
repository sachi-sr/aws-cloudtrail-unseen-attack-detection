
"""
Save trained models, predictions, scores, thresholds,
and evaluation results.
"""

import json
import re

import joblib
import pandas as pd

from src.config import (
    MODELS_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
)


def _safe_filename(name: str) -> str:
    """Convert a model name into a filesystem-safe filename."""

    filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.lower())
    return filename.strip("_")


def save_trained_models(models: dict) -> None:
    """Save all trained model pipelines using joblib."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        filename = _safe_filename(model_name) + ".joblib"
        output_path = MODELS_DIR / filename

        joblib.dump(model, output_path)

        print(f"Saved model: {output_path}")


def save_threshold_information(
    threshold_information: dict,
    filename: str = "threshold_information.json",
) -> None:
    """Save validation-calibrated thresholds as JSON."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = MODELS_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            threshold_information,
            file,
            indent=4,
        )

    print(f"Saved thresholds: {output_path}")


def save_evaluation_tables(
    results_df: pd.DataFrame,
    unseen_results_df: pd.DataFrame,
    scenario_results_df: pd.DataFrame,
) -> None:
    """Save overall, unseen, and individual-scenario metrics."""

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    tables = {
        "model_metrics_six_models.csv": results_df,
        "unseen_attack_metrics_six_models.csv": unseen_results_df,
        "individual_scenario_metrics_six_models.csv": scenario_results_df,
    }

    for filename, dataframe in tables.items():
        output_path = METRICS_DIR / filename
        dataframe.to_csv(output_path, index=False)
        print(f"Saved metrics: {output_path}")


def save_predictions_and_scores(
    test_df: pd.DataFrame,
    model_predictions: dict,
    model_scores: dict,
    fixed_fpr_predictions: dict | None = None,
) -> None:
    """Save full-test predictions and continuous anomaly scores."""

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    if len(test_df) == 0:
        raise ValueError("Test DataFrame is empty.")

    predictions_data = {
        "actual_label": test_df["label"].to_numpy(),
        "attack_name": test_df["attack_name"].to_numpy(),
    }

    for model_name, predictions in model_predictions.items():
        if len(predictions) != len(test_df):
            raise ValueError(
                f"{model_name} prediction length does not match test data."
            )

        predictions_data[_safe_filename(model_name)] = predictions

    scores_data = {}

    for model_name, scores in model_scores.items():
        if len(scores) != len(test_df):
            raise ValueError(
                f"{model_name} score length does not match test data."
            )

        scores_data[_safe_filename(model_name) + "_score"] = scores

    pd.DataFrame(predictions_data).to_csv(
        PREDICTIONS_DIR / "all_model_predictions.csv",
        index=False,
    )

    pd.DataFrame(scores_data).to_csv(
        PREDICTIONS_DIR / "all_model_scores.csv",
        index=False,
    )

    if fixed_fpr_predictions:
        fixed_fpr_data = {
            f"target_fpr_{int(target_fpr * 100)}_percent": predictions
            for target_fpr, predictions in fixed_fpr_predictions.items()
        }

        pd.DataFrame(fixed_fpr_data).to_csv(
            PREDICTIONS_DIR / "benign_if_fixed_fpr_predictions.csv",
            index=False,
        )

    print("Predictions and anomaly scores saved.")
