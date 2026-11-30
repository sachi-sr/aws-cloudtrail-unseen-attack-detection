
"""
Save processed CloudTrail datasets as CSV files.
"""

import pandas as pd

from src.config import PROCESSED_DATA_DIR


def save_processed_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Save all processed training and test datasets."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    datasets = {
        "train_features.csv": train_df,
        "test_features.csv": test_df,
        "X_train.csv": X_train,
        "X_test.csv": X_test,
        "y_train.csv": y_train,
        "y_test.csv": y_test,
    }

    for filename, dataset in datasets.items():
        output_path = PROCESSED_DATA_DIR / filename

        dataset.to_csv(
            output_path,
            index=False,
        )

        print(f"Saved: {output_path}")

    print("\nAll processed feature files saved!")


def save_test_attack_scenarios(
    test_df: pd.DataFrame,
) -> None:
    """Save test attack names and labels for later evaluation."""

    required_columns = {"attack_name", "label"}

    missing_columns = required_columns - set(test_df.columns)

    if missing_columns:
        raise ValueError(
            "Test dataset is missing columns: "
            f"{sorted(missing_columns)}"
        )

    output_path = (
        PROCESSED_DATA_DIR / "test_attack_scenarios.csv"
    )

    test_df[
        ["attack_name", "label"]
    ].to_csv(
        output_path,
        index=False,
    )

    print(f"Saved: {output_path}")
