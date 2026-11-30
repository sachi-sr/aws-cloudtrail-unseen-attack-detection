
"""
Build feature datasets and separate features from target labels.

"""

import pandas as pd

from src.config import LEAKAGE_COLUMNS, TARGET
from src.features.feature_extraction import create_feature_dataframe


def build_feature_datasets(
    base_records: list[dict],
    train_records: list[dict],
    test_records: list[dict],
) -> dict:
    """
    Create feature DataFrames for base, official train, and official test.

    The base and official training datasets are combined for training.
    The official test dataset remains separate.
    """

    df_base = create_feature_dataframe(
        base_records,
        "base_train",
    )

    df_train = create_feature_dataframe(
        train_records,
        "official_train",
    )

    df_test = create_feature_dataframe(
        test_records,
        "official_test",
    )

    train_df = pd.concat(
        [df_base, df_train],
        ignore_index=True,
    )

    test_df = df_test.copy()

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    return {
        "base_df": df_base,
        "official_train_df": df_train,
        "train_df": train_df,
        "test_df": test_df,
    }


def separate_features_and_labels(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """
    Separate model input features and target labels.

    label, attack_name, and split are excluded from model inputs
    to prevent target leakage and preserve evaluation metadata.
    """

    for column in LEAKAGE_COLUMNS:
        if column not in train_df.columns:
            raise ValueError(
                f"Training dataset is missing required column: {column}"
            )

        if column not in test_df.columns:
            raise ValueError(
                f"Test dataset is missing required column: {column}"
            )

    X_train = train_df.drop(columns=LEAKAGE_COLUMNS)
    y_train = train_df[TARGET].astype(int)

    X_test = test_df.drop(columns=LEAKAGE_COLUMNS)
    y_test = test_df[TARGET].astype(int)

    print("\nFeature and label dimensions:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }
