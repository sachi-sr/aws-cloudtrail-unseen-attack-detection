
"""
Export seen-versus-unseen generalization results.
"""

from pathlib import Path

import pandas as pd

from src.config import METRICS_DIR


def export_generalization_results(
    comparison_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    output_dir: str | Path = METRICS_DIR,
) -> None:
    """Save model-level and attack-scenario-level results as CSV."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = (
        output_dir / "unseen_attack_model_comparison.csv"
    )

    scenario_path = (
        output_dir / "unseen_attack_scenario_results.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    scenario_df.to_csv(
        scenario_path,
        index=False,
    )

    print(f"Saved: {comparison_path}")
    print(f"Saved: {scenario_path}")
