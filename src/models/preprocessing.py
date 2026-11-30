
"""
Feature preprocessing pipeline for CloudTrail ML models.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    EXCLUDED_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TEXT_FEATURES,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TFIDF_MIN_DF,
    TFIDF_SUBLINEAR_TF,
)


def prepare_feature_frames(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove excluded features and prepare numeric, categorical,
    and combined text columns.

    Returns copies so the original DataFrames remain unchanged.
    """

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Remove excluded features from both datasets.
    X_train = X_train.drop(
        columns=EXCLUDED_FEATURES,
        errors="ignore",
    )

    X_test = X_test.drop(
        columns=EXCLUDED_FEATURES,
        errors="ignore",
    )

    # Confirm that both datasets have the same columns.
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and test columns do not match after exclusions."
        )

    # Check that all expected feature columns exist.
    required_features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + TEXT_FEATURES
    )

    missing_features = [
        column for column in required_features
        if column not in X_train.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required model features: {missing_features}"
        )

    # Convert numeric features.
    for column in NUMERIC_FEATURES:
        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce",
        )

        X_test[column] = pd.to_numeric(
            X_test[column],
            errors="coerce",
        )

    # Prepare categorical features.
    for column in CATEGORICAL_FEATURES:
        X_train[column] = (
            X_train[column]
            .fillna("Unknown")
            .astype(str)
        )

        X_test[column] = (
            X_test[column]
            .fillna("Unknown")
            .astype(str)
        )

    # Combine text features into one text field.
    X_train["text_blob"] = combine_text_features(X_train)
    X_test["text_blob"] = combine_text_features(X_test)

    print("Feature preparation completed.")
    print("Remaining features:", X_train.shape[1])
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_test


def combine_text_features(
    dataframe: pd.DataFrame,
) -> pd.Series:
    """Combine the selected text columns into one string per event."""

    return (
        dataframe[TEXT_FEATURES]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
    )


def build_preprocessor() -> ColumnTransformer:
    """
    Build the numeric, categorical, and text preprocessing pipeline.

    The TF-IDF configuration follows notebook cell 57.
    """

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(with_mean=False),
            ),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    text_transformer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        sublinear_tf=TFIDF_SUBLINEAR_TF,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
            (
                "text",
                text_transformer,
                "text_blob",
            ),
        ],
        remainder="drop",
    )

    print("Preprocessing pipeline created!")

    return preprocessor


def calculate_scale_pos_weight(
    y_train: pd.Series,
) -> float:
    """
    Calculate the positive-class weight for XGBoost.

    Formula: number of benign records / number of attack records.
    """

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError(
            "Training data contains no positive attack records."
        )

    scale_pos_weight = negative_count / positive_count

    print("Benign:", negative_count)
    print("Attacks:", positive_count)
    print("Scale positive weight:", scale_pos_weight)

    return scale_pos_weight
