
import json
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)


def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION EVALUATION")
    print("=" * 60)

    file_path = Path(
        "results/predictions/logistic_regression_predictions.csv"
    )

    df = pd.read_csv(file_path)

    y_true = df["actual_label"]
    y_pred = df["predicted_label"]
    y_prob = df["attack_probability"]

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    # Evaluation metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) else 0

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    print("\nCONFUSION MATRIX")
    print("-" * 40)
    print(f"True Negatives  (TN): {tn}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"True Positives  (TP): {tp}")

    print("\nPERFORMANCE METRICS")
    print("-" * 40)

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "False Positive Rate": fpr,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    }

    for name, value in metrics.items():
        print(f"{name:25s}: {value:.4f}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 40)

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["Benign", "Attack"],
            zero_division=0
        )
    )

    # Save metrics
    output_dir = Path("results/metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "logistic_regression_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print("Metrics saved successfully.")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
