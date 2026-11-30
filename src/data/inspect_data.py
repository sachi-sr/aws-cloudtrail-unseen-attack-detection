
"""
Dataset inspection utilities for AWS CloudTrail.

Includes directory inspection, metadata analysis,
attack-scenario validation, data-quality checks,
and exploratory data visualizations.
"""
import json
from pathlib import Path
from collections import Counter
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def print_directory_tree(
    extract_dir: str | Path,
    max_files: int = 5
) -> None:
    """Display the extracted dataset directory structure."""

    extract_dir = Path(extract_dir)

    if not extract_dir.exists():
        raise FileNotFoundError(f"Directory not found: {extract_dir}")

    if not extract_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory: {extract_dir}")

    if max_files < 0:
        raise ValueError("max_files cannot be negative")

    directories = sorted(
        [extract_dir] + [
            path for path in extract_dir.rglob("*")
            if path.is_dir()
        ],
        key=lambda path: str(path)
    )

    for root in directories:
        level = len(root.relative_to(extract_dir).parts)
        indent = " " * 4 * level

        print(f"{indent}{root.name}/")

        filenames = sorted(
            path.name for path in root.iterdir()
            if path.is_file()
        )

        for filename in filenames[:max_files]:
            print(f"{indent}    {filename}")

        remaining = len(filenames) - max_files

        if remaining > 0:
            print(f"{indent}    ... and {remaining} more files")


def inspect_metadata(records: list[dict], name: str) -> dict:
    """Inspect attack labels and sampling metadata."""

    attack_counts = Counter(
        record.get("attack_name")
        for record in records
        if record.get("attack_name") is not None
    )

    sampling_counts = Counter(
        record.get("should_sample")
        for record in records
        if "should_sample" in record
    )

    missing_attack_name = sum(
        1 for record in records
        if record.get("attack_name") is None
    )

    print(f"\n{'=' * 50}")
    print(f"METADATA INSPECTION: {name}")
    print(f"{'=' * 50}")
    print(f"Total records: {len(records)}")
    print(f"Records missing attack_name: {missing_attack_name}")

    print("\nAttack scenario counts:")
    for attack, count in attack_counts.most_common():
        print(f"  {attack}: {count}")

    print("\nSampling metadata:")
    for value, count in sampling_counts.items():
        print(f"  {value}: {count}")

    return {
        "dataset": name,
        "total_records": len(records),
        "missing_attack_name": missing_attack_name,
        "attack_counts": dict(attack_counts),
        "sampling_counts": dict(sampling_counts),
    }


def summarize_attack_scenarios(
    train_records: list[dict],
    test_records: list[dict]
) -> dict:
    """Compare attack scenario counts in training and test datasets."""

    train_counts = Counter(
        record.get("attack_name")
        for record in train_records
        if record.get("attack_name") is not None
    )

    test_counts = Counter(
        record.get("attack_name")
        for record in test_records
        if record.get("attack_name") is not None
    )

    all_scenarios = sorted(set(train_counts) | set(test_counts))

    print("\nATTACK SCENARIO DISTRIBUTION")
    print("-" * 65)
    print(f"{'Attack Scenario':40} {'Train':>10} {'Test':>10}")

    for scenario in all_scenarios:
        print(
            f"{scenario:40} "
            f"{train_counts.get(scenario, 0):>10} "
            f"{test_counts.get(scenario, 0):>10}"
        )

    return {
        "train_counts": dict(train_counts),
        "test_counts": dict(test_counts),
    }


def validate_attack_splits(
    train_records: list[dict],
    test_records: list[dict],
    seen_attacks: list[str],
    unseen_attacks: list[str]
) -> dict:
    """Validate the intended seen/unseen attack scenario split."""

    train_scenarios = {
        record.get("attack_name")
        for record in train_records
        if record.get("attack_name") is not None
    }

    test_scenarios = {
        record.get("attack_name")
        for record in test_records
        if record.get("attack_name") is not None
    }

    seen_attacks = set(seen_attacks)
    unseen_attacks = set(unseen_attacks)

    missing_unseen = unseen_attacks - test_scenarios
    unseen_in_training = unseen_attacks & train_scenarios
    missing_seen = seen_attacks - train_scenarios

    print("\nATTACK SPLIT VALIDATION")
    print("-" * 50)

    print(f"Training scenarios: {sorted(train_scenarios)}")
    print(f"Test scenarios: {sorted(test_scenarios)}")

    print(f"\nExpected seen attacks: {sorted(seen_attacks)}")
    print(f"Expected unseen attacks: {sorted(unseen_attacks)}")

    print(f"\nSeen attacks missing from training: {sorted(missing_seen)}")
    print(f"Unseen attacks missing from test: {sorted(missing_unseen)}")
    print(f"Unseen attacks found in training: {sorted(unseen_in_training)}")

    valid = (
        not missing_unseen
        and not unseen_in_training
        and not missing_seen
    )

    print(f"\nSplit validation: {'PASSED' if valid else 'CHECK REQUIRED'}")

    return {
        "train_scenarios": train_scenarios,
        "test_scenarios": test_scenarios,
        "missing_unseen": missing_unseen,
        "unseen_in_training": unseen_in_training,
        "missing_seen": missing_seen,
        "valid": valid,
    }


def analyze_data_quality(df: pd.DataFrame) -> dict:
    """Analyze duplicate records, event IDs, and missing values."""

    print("\nDATA QUALITY ANALYSIS")
    print("-" * 50)

    # Identify exact duplicate rows.
    # Convert each complete row to a stable JSON string.
    # This supports nested dictionaries and lists in CloudTrail records.
    row_fingerprints = df.apply(
        lambda row: json.dumps(
            row.to_dict(),
            sort_keys=True,
            default=str
        ),
        axis=1
    )

    exact_duplicates = int(row_fingerprints.duplicated().sum())

    # Identify duplicate event IDs, if the column exists.
    if "eventID" in df.columns:
        duplicate_event_ids = int(
            df["eventID"].duplicated().sum()
        )
        unique_duplicate_event_ids = int(
            df.loc[
                df["eventID"].duplicated(keep=False),
                "eventID"
            ].nunique()
        )
    else:
        duplicate_event_ids = None
        unique_duplicate_event_ids = None

    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]

    print(f"Total records: {len(df)}")
    print(f"Exact duplicate rows: {exact_duplicates}")

    if duplicate_event_ids is not None:
        print(f"Duplicate eventID records: {duplicate_event_ids}")
        print(
            "Unique eventIDs involved in duplicates: "
            f"{unique_duplicate_event_ids}"
        )
    else:
        print("eventID column not found.")

    print("\nMissing values by column:")
    if missing_values.empty:
        print("No missing values found.")
    else:
        print(missing_values.to_string())

    return {
        "total_records": len(df),
        "exact_duplicates": exact_duplicates,
        "duplicate_event_ids": duplicate_event_ids,
        "unique_duplicate_event_ids": unique_duplicate_event_ids,
        "missing_values": missing_values.to_dict(),
    }


def plot_dataset_distributions(
    df: pd.DataFrame,
    missing: pd.Series | None = None
) -> None:
    """Generate exploratory plots for dataset distributions."""

    sns.set_theme(style="whitegrid")

    # Plot missing values.
    if missing is None:
        missing = df.isnull().sum()

    missing = missing[missing > 0]

    if not missing.empty:
        plt.figure(figsize=(12, 5))
        missing.sort_values(ascending=False).plot(kind="bar")
        plt.title("Missing Values by Column")
        plt.xlabel("Columns")
        plt.ylabel("Missing Value Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()

    # Plot the most frequent event names.
    if "eventName" in df.columns:
        top_events = df["eventName"].value_counts().head(20)

        plt.figure(figsize=(12, 6))
        sns.barplot(
            x=top_events.values,
            y=top_events.index
        )
        plt.title("Top 20 Most Frequent CloudTrail Events")
        plt.xlabel("Event Count")
        plt.ylabel("Event Name")
        plt.tight_layout()
        plt.show()

    # Plot benign and adversarial label distribution.
    if "label" in df.columns:
        label_counts = df["label"].value_counts().sort_index()

        plt.figure(figsize=(7, 5))
        sns.barplot(
            x=label_counts.index.astype(str),
            y=label_counts.values
        )
        plt.title("Benign vs Adversarial Event Distribution")
        plt.xlabel("Label (0 = Benign, 1 = Adversarial)")
        plt.ylabel("Number of Records")
        plt.tight_layout()
        plt.show()
