
"""
Visualization utilities for model comparison and evaluation.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


def plot_model_comparisons(
    results_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Plot F1, recall, and false-positive-rate comparisons."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    plots = [
        ("F1", "F1 Score Comparison"),
        ("Recall", "Attack Recall Comparison"),
        ("FPR", "False Positive Rate Comparison"),
    ]

    for metric, title in plots:
        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=results_df,
            x="Model",
            y=metric,
        )

        plt.title(title)
        plt.ylabel(metric)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()

        filename = f"{metric.lower()}_comparison.png"
        plt.savefig(output_dir / filename, dpi=300)
        plt.show()
        plt.close()


def plot_confusion_matrices(
    y_true,
    model_predictions: dict,
    output_dir: str | Path,
) -> None:
    """Save a confusion matrix for each model."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for model_name, predictions in model_predictions.items():
        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        )

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            xticklabels=["Benign", "Attack"],
            yticklabels=["Benign", "Attack"],
        )

        plt.title(f"{model_name} - Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "")
            .replace("(", "")
            .replace(")", "")
            + "_confusion_matrix.png"
        )

        plt.savefig(output_dir / filename, dpi=300)
        plt.show()
        plt.close()


def plot_unseen_attack_recall(
    scenario_results_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Compare model recall for each unseen attack scenario."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    recall_columns = [
        column
        for column in scenario_results_df.columns
        if column.endswith("_Recall")
    ]

    if not recall_columns:
        raise ValueError(
            "No per-model recall columns found in scenario results."
        )

    plot_df = scenario_results_df[
        ["Attack_Scenario"] + recall_columns
    ].copy()

    plot_df = plot_df.set_index("Attack_Scenario")

    plot_df.columns = [
        column.replace("_Recall", "")
        for column in plot_df.columns
    ]

    ax = plot_df.plot(
        kind="bar",
        figsize=(16, 8),
    )

    ax.set_title(
        "Unseen Attack Detection Recall - Model Comparison"
    )
    ax.set_xlabel("Unseen Attack Scenario")
    ax.set_ylabel("Recall")
    plt.xticks(rotation=35, ha="right")
    plt.legend(
        title="Model",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    plt.tight_layout()

    plt.savefig(
        output_dir / "unseen_attack_recall_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()
    plt.close()
