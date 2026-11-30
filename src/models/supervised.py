
"""
Supervised models for AWS CloudTrail attack detection.
"""

import time

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def train_supervised_models(
    preprocessor,
    X_train,
    y_train,
    scale_pos_weight: float,
) -> dict:
    """Build and train Logistic Regression, Random Forest, and XGBoost."""

    model_definitions = {
        "Logistic Regression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                solver="liblinear",
            )),
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", RandomForestClassifier(
                n_estimators=250,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),

        "XGBoost": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }

    trained_models = {}
    training_times = {}

    for model_name, model in model_definitions.items():
        print(f"\nTraining {model_name}...")

        start_time = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start_time

        trained_models[model_name] = model
        training_times[model_name] = elapsed

        print(f"{model_name} trained.")
        print(f"Training time: {elapsed:.4f} seconds")

    return {
        "models": trained_models,
        "training_times": training_times,
    }


def generate_supervised_predictions(
    trained_models: dict,
    X_test,
) -> dict:
    """Generate class predictions and positive-class probabilities."""

    predictions = {}
    probabilities = {}

    for model_name, model in trained_models.items():
        predictions[model_name] = model.predict(X_test)

        probabilities[model_name] = (
            model.predict_proba(X_test)[:, 1]
        )

        print(f"{model_name}: predictions generated.")

    return {
        "predictions": predictions,
        "probabilities": probabilities,
    }
