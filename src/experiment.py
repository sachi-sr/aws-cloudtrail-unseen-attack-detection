
"""
Central experiment runner for AWS CloudTrail unseen attack detection.

Runs six model configurations and evaluates unseen attacks.
"""

import pandas as pd
import numpy as np

from src.config import (
    PROCESSED_DATA_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
)

from src.models.preprocessing import (
    prepare_feature_frames,
    build_preprocessor,
    calculate_scale_pos_weight,
)

from src.models.supervised import (
    train_supervised_models,
    generate_supervised_predictions,
)

from src.models.isolation_forest import (
    train_original_isolation_forest,
    train_benign_only_isolation_forest,
)

from src.models.one_class_svm import train_one_class_svm

from src.evaluation.metrics import evaluate_model

from src.evaluation.thresholds import (
    find_best_f1_threshold,
    calibrate_fixed_fpr_thresholds,
)

from src.evaluation.unseen_attack import (
    create_unseen_evaluation_subset,
    evaluate_unseen_models,
    evaluate_individual_scenarios,
)

from src.evaluation.plots import (
    plot_model_comparisons,
    plot_confusion_matrices,
    plot_unseen_attack_recall,
)

from src.evaluation.save_results import (
    save_trained_models,
    save_threshold_information,
    save_evaluation_tables,
    save_predictions_and_scores,
)


def load_processed_data() -> dict:
    """Load the CSV files produced by the data preparation stage."""

    required_files = [
        "X_train.csv",
        "X_test.csv",
        "y_train.csv",
        "y_test.csv",
        "test_features.csv",
    ]

    missing = [
        filename
        for filename in required_files
        if not (PROCESSED_DATA_DIR / filename).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing processed files: "
            f"{missing}. Run the data preparation stage first."
        )

    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")

    y_train = pd.read_csv(PROCESSED_DATA_DIR / "y_train.csv").iloc[:, 0]
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv").iloc[:, 0]

    test_df = pd.read_csv(
        PROCESSED_DATA_DIR / "test_features.csv"
    )

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    if not (len(X_test) == len(y_test) == len(test_df)):
        raise ValueError(
            "Test feature, label, and metadata row counts do not match."
        )

    if not (len(X_train) == len(y_train)):
        raise ValueError(
            "Training feature and label row counts do not match."
        )

    print("Processed datasets loaded.")
    print("Training records:", len(X_train))
    print("Test records:", len(X_test))

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_df": test_df,
    }


def run_experiment() -> dict:
    """Run the complete six-model experiment."""

    data = load_processed_data()

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    test_df = data["test_df"]

    # 1. Prepare features.
    X_train, X_test = prepare_feature_frames(
        X_train,
        X_test,
    )

    preprocessor = build_preprocessor()

    scale_pos_weight = calculate_scale_pos_weight(y_train)

    # 2. Train the three supervised models.
    supervised = train_supervised_models(
        preprocessor,
        X_train,
        y_train,
        scale_pos_weight,
    )

    supervised_models = supervised["models"]

    supervised_output = generate_supervised_predictions(
        supervised_models,
        X_test,
    )

    model_predictions = dict(
        supervised_output["predictions"]
    )

    model_scores = dict(
        supervised_output["probabilities"]
    )

    training_times = dict(
        supervised["training_times"]
    )

    # 3. Train original Isolation Forest.
    original_if = train_original_isolation_forest(
        preprocessor,
        X_train,
        X_test,
    )

    model_predictions["Isolation Forest - Original"] = (
        original_if["test_predictions"]
    )

    model_scores["Isolation Forest - Original"] = (
        original_if["test_scores"]
    )

    training_times["Isolation Forest - Original"] = (
        original_if["training_time"]
    )

    # 4. Train benign-only Isolation Forest.
    benign_if = train_benign_only_isolation_forest(
        preprocessor,
        X_train,
        y_train,
        X_test,
    )

    benign_if_f1 = find_best_f1_threshold(
        benign_if["y_validation"],
        benign_if["validation_scores"],
    )

    benign_if_thresholds = calibrate_fixed_fpr_thresholds(
        benign_if["y_validation"],
        benign_if["validation_scores"],
    )

    benign_if_predictions = (
        benign_if["test_scores"] >= benign_if_f1["threshold"]
    ).astype(int)

    model_predictions["Isolation Forest - Benign Only"] = (
        benign_if_predictions
    )

    model_scores["Isolation Forest - Benign Only"] = (
        benign_if["test_scores"]
    )

    training_times["Isolation Forest - Benign Only"] = (
        benign_if["training_time"]
    )

    benign_if_fixed_fpr_predictions = {
        target_fpr: (
            benign_if["test_scores"] >= threshold
        ).astype(int)
        for target_fpr, threshold in benign_if_thresholds.items()
    }

    # 5. Train One-Class SVM.
    ocsvm = train_one_class_svm(
        preprocessor,
        X_train,
        y_train,
        X_test,
    )

    ocsvm_predictions = (
        ocsvm["test_scores"] >= ocsvm["f1_threshold"]
    ).astype(int)

    model_predictions["One-Class SVM"] = ocsvm_predictions
    model_scores["One-Class SVM"] = ocsvm["test_scores"]

    training_times["One-Class SVM"] = ocsvm["training_time"]

    ocsvm_fixed_fpr_predictions = {
        target_fpr: (
            ocsvm["test_scores"] >= threshold
        ).astype(int)
        for target_fpr, threshold in ocsvm[
            "fixed_fpr_thresholds"
        ].items()
    }

    # 6. Overall official test evaluation.
    overall_results = []

    for model_name, predictions in model_predictions.items():
        result = evaluate_model(
            model_name,
            y_test,
            predictions,
            model_scores[model_name],
            training_times[model_name],
        )

        overall_results.append(result)

    results_df = pd.DataFrame(overall_results)

    # 7. Unseen attack evaluation.
    unseen_subset = create_unseen_evaluation_subset(
        test_df
    )

    unseen_results_df = evaluate_unseen_models(
        unseen_subset["y_true"],
        unseen_subset["indices"],
        model_predictions,
        model_scores,
    )

    scenario_results_df = evaluate_individual_scenarios(
        test_df,
        model_predictions,
    )

    # 8. Fixed-FPR test evaluation for benign-only IF.
    benign_fixed_fpr_results = []

    for target_fpr, predictions in (
        benign_if_fixed_fpr_predictions.items()
    ):
        result = evaluate_model(
            f"Benign IF - Target FPR {target_fpr:.0%}",
            y_test,
            predictions,
            benign_if["test_scores"],
        )

        result["Target_FPR"] = target_fpr
        result["Threshold"] = benign_if_thresholds[target_fpr]

        benign_fixed_fpr_results.append(result)

    benign_fixed_fpr_df = pd.DataFrame(
        benign_fixed_fpr_results
    )

    # 9. Fixed-FPR test evaluation for One-Class SVM.
    ocsvm_fixed_fpr_results = []

    for target_fpr, predictions in (
        ocsvm_fixed_fpr_predictions.items()
    ):
        result = evaluate_model(
            f"One-Class SVM - Target FPR {target_fpr:.0%}",
            y_test,
            predictions,
            ocsvm["test_scores"],
        )

        result["Target_FPR"] = target_fpr
        result["Threshold"] = ocsvm[
            "fixed_fpr_thresholds"
        ][target_fpr]

        ocsvm_fixed_fpr_results.append(result)

    ocsvm_fixed_fpr_df = pd.DataFrame(
        ocsvm_fixed_fpr_results
    )

    # 10. Save all six model pipelines.
    trained_models = {
        **supervised_models,
        "Isolation Forest - Original": original_if["model"],
        "Isolation Forest - Benign Only": benign_if["model"],
        "One-Class SVM": ocsvm["model"],
    }

    save_trained_models(trained_models)

    threshold_information = {
        "random_state": RANDOM_STATE,
        "benign_isolation_forest": {
            "f1_optimized_threshold": benign_if_f1["threshold"],
            "fixed_fpr_thresholds": {
                str(key): float(value)
                for key, value in benign_if_thresholds.items()
            },
        },
        "one_class_svm": {
            "f1_optimized_threshold": ocsvm["f1_threshold"],
            "fixed_fpr_thresholds": {
                str(key): float(value)
                for key, value in ocsvm[
                    "fixed_fpr_thresholds"
                ].items()
            },
            "training_sample_size": len(ocsvm["X_ocsvm_fit"]),
            "nu": 0.05,
            "kernel": "rbf",
            "gamma": "scale",
            "svd_components": 50,
        },
    }

    save_threshold_information(threshold_information)

    save_evaluation_tables(
        results_df,
        unseen_results_df,
        scenario_results_df,
    )

    save_predictions_and_scores(
        test_df,
        model_predictions,
        model_scores,
        benign_if_fixed_fpr_predictions,
    )

    # Save separate fixed-FPR tables.
    from src.config import METRICS_DIR

    benign_fixed_fpr_df.to_csv(
        METRICS_DIR / "benign_if_fixed_fpr_test_results.csv",
        index=False,
    )

    ocsvm_fixed_fpr_df.to_csv(
        METRICS_DIR / "ocsvm_fixed_fpr_test_results.csv",
        index=False,
    )

    pd.DataFrame([
        {
            "Target_FPR": key,
            "Threshold": value,
        }
        for key, value in ocsvm[
            "fixed_fpr_thresholds"
        ].items()
    ]).to_csv(
        METRICS_DIR / "ocsvm_validation_fpr_thresholds.csv",
        index=False,
    )

    # 11. Generate plots.
    plot_model_comparisons(
        results_df,
        PLOTS_DIR,
    )

    plot_confusion_matrices(
        y_test,
        model_predictions,
        PLOTS_DIR / "confusion_matrices",
    )

    plot_unseen_attack_recall(
        scenario_results_df,
        PLOTS_DIR,
    )

    # 12. Final verification.
    expected_models = {
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
        "Isolation Forest - Original",
        "Isolation Forest - Benign Only",
        "One-Class SVM",
    }

    if set(results_df["Model"]) != expected_models:
        raise AssertionError(
            "The final comparison does not contain exactly six models."
        )

    if len(scenario_results_df) != 7:
        raise AssertionError(
            "Expected results for all seven unseen attack scenarios."
        )

    print("\n========== FINAL EXPERIMENT SUMMARY ==========")
    print("Model configurations:", len(results_df))
    print("Unseen scenarios evaluated:", len(scenario_results_df))

    print("\nOverall model comparison:")
    print(
        results_df[
            ["Model", "Accuracy", "Precision", "Recall", "F1", "FPR"]
        ].round(4).to_string(index=False)
    )

    return {
        "results": results_df,
        "unseen_results": unseen_results_df,
        "scenario_results": scenario_results_df,
        "model_predictions": model_predictions,
        "model_scores": model_scores,
        "trained_models": trained_models,
        "benign_if_fixed_fpr_results": benign_fixed_fpr_df,
        "ocsvm_fixed_fpr_results": ocsvm_fixed_fpr_df,
    }
