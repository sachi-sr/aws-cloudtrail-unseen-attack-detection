
"""
Seen-versus-unseen attack generalization evaluation.
"""

import numpy as np
import pandas as pd

from src.config import SEEN_ATTACKS, UNSEEN_ATTACKS
from src.evaluation.metrics import evaluate_model


def create_evaluation_masks(
    test_df: pd.DataFrame,
    seen_attacks: list[str] = SEEN_ATTACKS,
    unseen_attacks: list[str] = UNSEEN_ATTACKS,
) -> dict:
    """Create benign+seen and benign+unseen evaluation masks."""

    required = {"label", "attack_name"}
    missing = required - set(test_df.columns)

    if missing:
        raise ValueError(
            f"Test data is missing columns: {sorted(missing)}"
        )

    # Validate attack scenario definitions.
    seen_attacks = set(seen_attacks)
    unseen_attacks = set(unseen_attacks)

    if not seen_attacks or not unseen_attacks:
        raise ValueError(
            "Seen and unseen attack scenario lists cannot be empty."
        )

    if seen_attacks & unseen_attacks:
        raise ValueError(
            "Seen and unseen attack scenario definitions overlap: "
            f"{sorted(seen_attacks & unseen_attacks)}"
        )

    # Validate binary labels.
    labels = pd.to_numeric(
        test_df["label"], errors="raise"
    ).to_numpy()

    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError(
            "Test labels must contain only binary values (0 and 1)."
        )

    y = labels.astype(int)

    # Create evaluation masks.
    benign_mask = y == 0
    seen_mask = test_df["attack_name"].isin(seen_attacks).to_numpy()
    unseen_mask = test_df["attack_name"].isin(unseen_attacks).to_numpy()
    malicious_mask = y == 1

    if not (
        len(benign_mask) == len(seen_mask) == len(unseen_mask)
    ):
        raise ValueError(
            "Evaluation masks have inconsistent lengths."
        )

    # Check mask overlaps.
    if np.any(benign_mask & seen_mask):
        raise ValueError("Benign and seen masks overlap.")

    if np.any(benign_mask & unseen_mask):
        raise ValueError("Benign and unseen masks overlap.")

    if np.any(seen_mask & unseen_mask):
        raise ValueError("Seen and unseen masks overlap.")

    # Verify attack labels.
    if not np.all(y[seen_mask] == 1):
        raise ValueError(
            "Seen attack records contain non-attack labels."
        )

    if not np.all(y[unseen_mask] == 1):
        raise ValueError(
            "Unseen attack records contain non-attack labels."
        )

    # Reject malicious records not classified as seen or unseen.
    classified_attack_mask = seen_mask | unseen_mask
    unclassified_mask = malicious_mask & ~classified_attack_mask

    if np.any(unclassified_mask):
        unknown_scenarios = (
            test_df.loc[unclassified_mask, "attack_name"]
            .fillna("<missing attack_name>")
            .unique()
            .tolist()
        )

        raise ValueError(
            "Found malicious test records that are not classified "
            "as seen or unseen attacks. "
            f"Unexpected scenarios: {unknown_scenarios}"
        )

    # Verify that all expected scenarios are present.
    unseen_present = set(
        test_df.loc[unseen_mask, "attack_name"].dropna().unique()
    )

    seen_present = set(
        test_df.loc[seen_mask, "attack_name"].dropna().unique()
    )

    missing_unseen = unseen_attacks - unseen_present
    missing_seen = seen_attacks - seen_present

    if missing_unseen:
        raise ValueError(
            "Unseen scenarios missing from test data: "
            f"{sorted(missing_unseen)}"
        )

    if missing_seen:
        raise ValueError(
            "Seen scenarios missing from test data: "
            f"{sorted(missing_seen)}"
        )

    # Construct evaluation subsets.
    unseen_eval_mask = benign_mask | unseen_mask
    seen_eval_mask = benign_mask | seen_mask

    print("Benign events:", int(benign_mask.sum()))
    print("Seen attack events:", int(seen_mask.sum()))
    print("Unseen attack events:", int(unseen_mask.sum()))
    print("Seen evaluation events:", int(seen_eval_mask.sum()))
    print("Unseen evaluation events:", int(unseen_eval_mask.sum()))

    return {
        "benign_mask": benign_mask,
        "seen_mask": seen_mask,
        "unseen_mask": unseen_mask,
        "seen_eval_mask": seen_eval_mask,
        "unseen_eval_mask": unseen_eval_mask,
    }


def build_model_thresholds(
    threshold_information: dict,
) -> dict:
    """
    Reproduce the threshold mapping in notebook cell 151.

    Note: the notebook applies the benign-only Isolation Forest
    F1 threshold to both Isolation Forest score streams.
    This is retained here to reproduce that experiment exactly.
    """

    benign_if_threshold = threshold_information[
        "benign_isolation_forest"
    ]["f1_optimized_threshold"]

    ocsvm_threshold = threshold_information[
        "one_class_svm"
    ]["f1_optimized_threshold"]

    return {
        "Logistic Regression": 0.5,
        "Random Forest": 0.5,
        "XGBoost": 0.5,
        "Isolation Forest - Original": benign_if_threshold,
        "Isolation Forest - Benign Only": benign_if_threshold,
        "One-Class SVM": ocsvm_threshold,
    }


def evaluate_seen_unseen_generalization(
    test_df: pd.DataFrame,
    model_scores: dict,
    model_thresholds: dict,
    masks: dict | None = None,
) -> pd.DataFrame:
    """Compare each model's performance on seen and unseen attacks."""

    if masks is None:
        masks = create_evaluation_masks(test_df)

    y = test_df["label"].astype(int).to_numpy()
    rows = []

    for model_name, scores in model_scores.items():

        if model_name not in model_thresholds:
            raise KeyError(
                f"No threshold configured for {model_name}."
            )

        scores = np.asarray(scores)

        if len(scores) != len(test_df):
            raise ValueError(
                f"{model_name} scores do not match test row count."
            )

        threshold = model_thresholds[model_name]

        seen_mask = masks["seen_eval_mask"]
        unseen_mask = masks["unseen_eval_mask"]

        seen_metrics = evaluate_model(
            model_name,
            y[seen_mask],
            (scores[seen_mask] >= threshold).astype(int),
            scores[seen_mask],
        )

        unseen_metrics = evaluate_model(
            model_name,
            y[unseen_mask],
            (scores[unseen_mask] >= threshold).astype(int),
            scores[unseen_mask],
        )

        rows.append({
            "Model": model_name,
            "Seen F1": seen_metrics["F1"],
            "Unseen F1": unseen_metrics["F1"],
            "Seen Recall": seen_metrics["Recall"],
            "Unseen Recall": unseen_metrics["Recall"],
            "Unseen Precision": unseen_metrics["Precision"],
            "Unseen FPR": unseen_metrics["FPR"],
            "Unseen PR-AUC": unseen_metrics["PR_AUC"],
            "Unseen ROC-AUC": unseen_metrics["ROC_AUC"],
            "Threshold": threshold,
        })

    comparison_df = pd.DataFrame(rows)

    return comparison_df.sort_values(
        by="Unseen F1",
        ascending=False,
    ).reset_index(drop=True)
