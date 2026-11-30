
import time
import joblib
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.models.preprocessing import (
    prepare_feature_frames,
    build_preprocessor
)

from src.config import RANDOM_STATE


def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION TRAINING")
    print("=" * 60)

    # 1. Load processed datasets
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
    print("Training benign:", int((y_train == 0).sum()))

    # 3. Create preprocessing + Logistic Regression pipeline
    logistic_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    solver="liblinear"
                )
            )
        ]
    )

    # 4. Train model
    print("\nTraining Logistic Regression...")

    start_time = time.time()

    logistic_model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("\nLogistic Regression trained!")
    print(f"Training time: {training_time:.2f} seconds")

    # 5. Generate predictions
    print("\nGenerating test predictions...")

    predictions = logistic_model.predict(X_test)

    probabilities = logistic_model.predict_proba(X_test)[:, 1]

    # 6. Save trained model
    models_dir = Path("results/models")
    predictions_dir = Path("results/predictions")

    models_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        logistic_model,
        models_dir / "logistic_regression.joblib"
    )

    # 7. Save predictions
    prediction_df = pd.DataFrame({
        "actual_label": y_test,
        "predicted_label": predictions,
        "attack_probability": probabilities,
        "attack_name": test_df["attack_name"]
    })

    prediction_df.to_csv(
        predictions_dir / "logistic_regression_predictions.csv",
        index=False
    )

    # 8. Basic prediction summary
    print("\nPREDICTION SUMMARY")
    print("-" * 40)

    print("Total predictions:", len(predictions))
    print("Predicted benign:", int((predictions == 0).sum()))
    print("Predicted attacks:", int((predictions == 1).sum()))

    print("\nFirst 10 predictions:")
    print(prediction_df.head(10).to_string(index=False))

    print("\nSaved model:")
    print(models_dir / "logistic_regression.joblib")

    print("\nSaved predictions:")
    print(predictions_dir / "logistic_regression_predictions.csv")

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION STAGE COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
