
import pandas as pd
from scipy.sparse import issparse

from src.models.preprocessing import (
    prepare_feature_frames,
    build_preprocessor
)

from src.config import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TEXT_FEATURES
)


def main():

    print("=" * 60)
    print("FEATURE PREPROCESSING VALIDATION")
    print("=" * 60)

    # Load processed datasets
    train_df = pd.read_csv("data/processed/train_features.csv")
    test_df = pd.read_csv("data/processed/test_features.csv")

    # Prepare feature frames
    X_train, X_test = prepare_feature_frames(
        train_df,
        test_df
    )

    print("\n1. FEATURE FRAME SHAPES")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    # Check feature groups
    print("\n2. FEATURE GROUP VALIDATION")

    for name, features in [
        ("Numeric", NUMERIC_FEATURES),
        ("Categorical", CATEGORICAL_FEATURES),
        ("Text", TEXT_FEATURES)
    ]:
        missing = [
            col for col in features
            if col not in X_train.columns
        ]

        print(f"{name}: {len(features)} expected features")
        print("Missing:", missing)

        assert not missing, f"{name} features are missing!"

    # Check combined text column
    assert "text_blob" in X_train.columns
    assert "text_blob" in X_test.columns

    print("\n3. TEXT FEATURE VALIDATION")
    print(X_train["text_blob"].head(3))

    # Build and fit preprocessing pipeline
    print("\n4. FITTING PREPROCESSOR")

    preprocessor = build_preprocessor()

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    print("Transformed training shape:",
          X_train_transformed.shape)

    print("Transformed testing shape:",
          X_test_transformed.shape)

    print("Sparse matrix:", issparse(X_train_transformed))

    assert X_train_transformed.shape[0] == len(X_train)
    assert X_test_transformed.shape[0] == len(X_test)
    assert X_train_transformed.shape[1] == X_test_transformed.shape[1]

    print("\n" + "=" * 60)
    print("PREPROCESSING VALIDATION SUCCESSFUL!")
    print("=" * 60)


if __name__ == "__main__":
    main()
