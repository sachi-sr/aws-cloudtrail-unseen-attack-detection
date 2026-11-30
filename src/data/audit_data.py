
"""
Final audit utilities for the prepared CloudTrail datasets.
"""

import pandas as pd


def inspect_feature_dtypes(X_train: pd.DataFrame) -> None:
    """Display the data type of every training feature."""

    print("\nFEATURE DATA TYPES")
    print("=" * 50)
    print(X_train.dtypes.to_string())


def inspect_feature_missing_values(
    X_train: pd.DataFrame,
) -> pd.Series:
    """Display training features containing missing values."""

    feature_missing = X_train.isnull().sum()

    feature_missing = feature_missing[
        feature_missing > 0
    ].sort_values(ascending=False)

    print("\nMISSING VALUES IN TRAINING FEATURES")
    print("=" * 50)

    if feature_missing.empty:
        print("No missing values found.")
    else:
        print(feature_missing.to_string())

    return feature_missing


def final_dataset_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> dict:
    """
    Print the final dataset audit.

    Checks record counts, labels, attack scenarios, missing values,
    and feature counts.
    """

    required_columns = {"label", "attack_name"}

    for name, dataframe in [
        ("Training", train_df),
        ("Testing", test_df),
    ]:
        missing_columns = required_columns - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"{name} dataset is missing columns: "
                f"{sorted(missing_columns)}"
            )

    print("\n========== FINAL DATA AUDIT ==========")

    print("\nTraining records:", len(train_df))
    print("Testing records:", len(test_df))

    print("\nTraining class distribution:")
    print(train_df["label"].value_counts())

    print("\nTesting class distribution:")
    print(test_df["label"].value_counts())

    print("\nTraining attack scenarios:")
    print(
        train_df["attack_name"].value_counts(dropna=True)
    )

    print("\nTesting attack scenarios:")
    print(
        test_df["attack_name"].value_counts(dropna=True)
    )

    print("\nTraining missing values:")
    print(X_train.isnull().sum().sum())

    print("\nTesting missing values:")
    print(X_test.isnull().sum().sum())

    print("\nTraining feature count:", X_train.shape[1])
    print("Testing feature count:", X_test.shape[1])

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and test feature columns do not match."
        )

    return {
        "training_records": len(train_df),
        "testing_records": len(test_df),
        "training_labels": train_df["label"].value_counts().to_dict(),
        "testing_labels": test_df["label"].value_counts().to_dict(),
        "training_missing_values": int(X_train.isnull().sum().sum()),
        "testing_missing_values": int(X_test.isnull().sum().sum()),
        "training_feature_count": X_train.shape[1],
        "testing_feature_count": X_test.shape[1],
        "feature_columns_match": True,
    }
