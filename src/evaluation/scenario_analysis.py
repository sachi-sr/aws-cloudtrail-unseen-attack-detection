
"""
Per-attack-scenario analysis for unseen CloudTrail attacks.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import recall_score

from src.config import UNSEEN_ATTACKS


def analyze_unseen_scenarios(
    test_df: pd.DataFrame,
    model_scores: dict,
    model_thresholds: dict,
    unseen_attacks: list[str] = UNSEEN_ATTACKS,
) -> pd.DataFrame:
    """Calculate detection counts and recall for each unseen attack."""

    if "attack_name" not in test_df.columns:
        raise ValueError("Test data has no attack_name column.")

    rows = []

    for model_name, scores in model_scores.items():
        scores = np.asarray(scores)

        if len(scores) != len(test_df):
            raise ValueError(
                f"{model_name} scores do not match test row count."
            )

        if model_name not in model_thresholds:
            raise KeyError(
                f"No threshold configured for {model_name}."
            )

        threshold = model_thresholds[model_name]

        for attack in unseen_attacks:
            mask = test_df["attack_name"].eq(attack).to_numpy()
            actual = test_df.loc[mask, "label"].astype(int).to_numpy()

            if len(actual) == 0:
                raise ValueError(
                    f"No test records found for {attack}."
                )

            if not np.all(actual == 1):
                raise ValueError(
                    f"{attack} includes records not labelled as attacks."
                )

            predictions = (
                scores[mask] >= threshold
            ).astype(int)

            rows.append({
                "Model": model_name,
                "Attack": attack,
                "Total Events": len(actual),
                "Detected": int(predictions.sum()),
                "Missed": int(len(actual) - predictions.sum()),
                "Recall": recall_score(
                    actual,
                    predictions,
                    zero_division=0,
                ),
                "Threshold": threshold,
            })

    return pd.DataFrame(rows)
