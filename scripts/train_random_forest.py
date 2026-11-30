
import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from src.models.preprocessing import (
    prepare_feature_frames,
    build_preprocessor
)

from src.config import RANDOM_STATE


def main():

    print("=" * 60)
    print("RANDOM FOREST TRAINING")
    print("=" * 60)

    # 1. Load datasets
    train_df = pd.read_csv("data/processed/train_features.csv")
    test_df = pd.read_csv("data/processed/test_features.csv")

    # 2. Separate features and labels
    y_train = train_df["label"].astype(int)
    y_test = test_df["label"].astype(int)

    X_train, X_test = prepare_feature_frames(
        train_df,
        test_df
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training attacks:", int(y_train.sum()))

    # 3. Build Random Forest pipeline
    random_forest_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=None,
                    min_samples_split=2,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    # 4. Train model
    print("\nTraining Random Forest...")

    start_time = time.time()

    random_forest_model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("\nRandom Forest trained!")
    print(f"Training time: {training_time:.2f} seconds")

    # 5. Generate predictions
    print("\nGenerating test predictions...")

    predictions = random_forest_model.predict(X_test)

    probabilities = random_forest_model.predict_proba(X_test)[:, 1]

    # 6. Save model
    models_dir = Path("results/models")
    predictions_dir = Path("results/predictions")

    models_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        random_forest_model,
        models_dir / "random_forest.joblib"
    )

    # 7. Save predictions
    prediction_df = pd.DataFrame({
        "actual_label": y_test,
        "predicted_label": predictions,
        "attack_probability": probabilities,
        "attack_name": test_df["attack_name"]
    })

    prediction_df.to_csv(
        predictions_dir / "random_forest_predictions.csv",
        index=False
    )

    # 8. Prediction summary
    print("\nPREDICTION SUMMARY")
    print("-" * 40)

    print("Total predictions:", len(predictions))
    print("Predicted benign:", int((predictions == 0).sum()))
    print("Predicted attacks:", int((predictions == 1).sum()))

    print("\nFirst 10 predictions:")
    print(prediction_df.head(10).to_string(index=False))

    print("\nModel saved:")
    print(models_dir / "random_forest.joblib")

    print("\nPredictions saved:")
    print(predictions_dir / "random_forest_predictions.csv")

    print("\n" + "=" * 60)
    print("RANDOM FOREST STAGE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
