
"""
Plots for seen-versus-unseen generalization evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay

from src.evaluation.generalization import create_evaluation_masks


def plot_unseen_confusion_matrices(
    test_df: pd.DataFrame,
    model_scores: dict,
    model_thresholds: dict,
    output_dir: str | Path,
) -> None:
    """Save a confusion matrix for each model on unseen evaluation data."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    masks = create_evaluation_masks(test_df)
    unseen_mask = masks["unseen_eval_mask"]

    y_true = test_df["label"].astype(int).to_numpy()[unseen_mask]

    for model_name, scores in model_scores.items():
        scores = np.asarray(scores)

        if len(scores) != len(test_df):
            raise ValueError(
                f"{model_name} scores do not match test row count."
            )

        if model_name not in model_thresholds:
            raise KeyError(
                f"No threshold configured for {model_name}."
            )

        threshold = model_thresholds[model_name]

        predictions = (
            scores[unseen_mask] >= threshold
        ).astype(int)

        figure, axis = plt.subplots(figsize=(6, 5))

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            predictions,
            labels=[0, 1],
            display_labels=["Benign", "Attack"],
            values_format="d",
            ax=axis,
        )

        axis.set_title(
            f"{model_name} - Unseen Attack Evaluation"
        )

        figure.tight_layout()

        filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "_")
            .replace("(", "")
            .replace(")", "")
            + "_unseen_confusion_matrix.png"
        )

        figure.savefig(
            output_dir / filename,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(figure)

    print(f"Unseen confusion matrices saved to: {output_dir}")


def plot_seen_unseen_f1(
    comparison_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Plot seen and unseen F1 side by side for each model."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = {"Model", "Seen F1", "Unseen F1"}
    missing = required - set(comparison_df.columns)

    if missing:
        raise ValueError(
            f"Comparison data is missing columns: {sorted(missing)}"
        )

    plot_df = comparison_df.set_index("Model")[
        ["Seen F1", "Unseen F1"]
    ]

    figure, axis = plt.subplots(figsize=(12, 6))

    plot_df.plot(
        kind="bar",
        ax=axis,
    )

    axis.set_title("Seen vs Unseen Attack F1 Comparison")
    axis.set_xlabel("Model")
    axis.set_ylabel("F1 Score")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(title="Evaluation group")

    figure.tight_layout()
    figure.savefig(
        output_dir / "seen_vs_unseen_f1.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    print("Seen-versus-unseen F1 plot saved.")
