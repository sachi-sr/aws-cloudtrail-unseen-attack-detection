
"""
Run the final seen-versus-unseen attack generalization analysis.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd

from src.config import (
    PROCESSED_DATA_DIR,
    PREDICTIONS_DIR,
    MODELS_DIR,
    PLOTS_DIR,
)

from src.evaluation.generalization import (
    build_model_thresholds,
    create_evaluation_masks,
    evaluate_seen_unseen_generalization,
)

from src.evaluation.scenario_analysis import (
    analyze_unseen_scenarios,
)

from src.evaluation.generalization_plots import (
    plot_unseen_confusion_matrices,
    plot_seen_unseen_f1,
)

from src.evaluation.export_generalization import (
    export_generalization_results,
)



SCORE_COLUMN_MAP = {
    "Logistic Regression": "logistic_regression_score",
    "Random Forest": "random_forest_score",
    "XGBoost": "xgboost_score",
    "Isolation Forest - Original": "isolation_forest_-_original_score",
    "Isolation Forest - Benign Only": "isolation_forest_-_benign_only_score",
    "One-Class SVM": "one-class_svm_score",
}


def load_generalization_inputs() -> dict:
    """Load saved test metadata, model scores, and thresholds."""

    test_path = PROCESSED_DATA_DIR / "test_features.csv"
    scores_path = PREDICTIONS_DIR / "all_model_scores.csv"
    thresholds_path = MODELS_DIR / "threshold_information.json"

    required_paths = [
        test_path,
        scores_path,
        thresholds_path,
    ]

    missing = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Required experiment outputs are missing:\n"
            + "\n".join(missing)
            + "\nRun the main experiment first."
        )

    test_df = pd.read_csv(test_path)
    scores_df = pd.read_csv(scores_path)

    with open(thresholds_path, encoding="utf-8") as file:
        threshold_information = json.load(file)

    if len(test_df) != len(scores_df):
        raise ValueError(
            "Test metadata and saved model scores have different row counts."
        )

    model_scores = {}

    for model_name, column_name in SCORE_COLUMN_MAP.items():
        if column_name not in scores_df.columns:
            raise ValueError(
                f"Missing score column: {column_name}"
            )

        model_scores[model_name] = scores_df[column_name].to_numpy()

    return {
        "test_df": test_df,
        "model_scores": model_scores,
        "threshold_information": threshold_information,
    }


def main():
    print("=" * 65)
    print("SEEN-VERSUS-UNSEEN ATTACK GENERALIZATION")
    print("=" * 65)

    data = load_generalization_inputs()

    test_df = data["test_df"]
    model_scores = data["model_scores"]

    model_thresholds = build_model_thresholds(
        data["threshold_information"]
    )

    # Verify evaluation groups.
    masks = create_evaluation_masks(test_df)

    # Model-level seen-versus-unseen comparison.
    comparison_df = evaluate_seen_unseen_generalization(
        test_df,
        model_scores,
        model_thresholds,
        masks,
    )

    print("\nSEEN VS UNSEEN MODEL COMPARISON")
    print(comparison_df.round(4).to_string(index=False))

    # Per-attack-scenario results.
    scenario_df = analyze_unseen_scenarios(
        test_df,
        model_scores,
        model_thresholds,
    )

    print("\nINDIVIDUAL UNSEEN ATTACK RESULTS")
    print(scenario_df.round(4).to_string(index=False))

    # Confusion matrices and comparison plot.
    plot_unseen_confusion_matrices(
        test_df,
        model_scores,
        model_thresholds,
        PLOTS_DIR / "unseen_generalization",
    )

    plot_seen_unseen_f1(
        comparison_df,
        PLOTS_DIR / "unseen_generalization",
    )

    # Export both tables.
    export_generalization_results(
        comparison_df,
        scenario_df,
    )

    print("\nGeneralization evaluation completed.")


if __name__ == "__main__":
    main()
