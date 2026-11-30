
"""
Dataset preparation utilities for AWS CloudTrail.

Responsibilities:
- Extract dataset ZIP archives.
- Load base, training and testing datasets.
- Combine records into a DataFrame.
- Generate binary attack labels.
"""

import zipfile
from pathlib import Path

import pandas as pd

from src.data.load_data import load_dataset_folder


REQUIRED_DATASETS = {
    "base": "base_a_Train_On.zip",
    "train": "train_labeled_a_Train_On.zip",
    "test": "labeled_cloudtrail_a_Test_On.zip",
}


def extract_dataset_archives(
    raw_dir: str | Path,
    extract_dir: str | Path,
    required_files: dict = REQUIRED_DATASETS
) -> None:
    """
    Extract the required AWS CloudTrail ZIP archives.

    Each archive is extracted into its own directory.
    """

    raw_dir = Path(raw_dir)
    extract_dir = Path(extract_dir)

    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}"
        )

    extract_dir.mkdir(parents=True, exist_ok=True)

    for filename in required_files.values():

        filepath = raw_dir / filename

        if not filepath.is_file():
            raise FileNotFoundError(
                f"Missing required dataset: {filepath}"
            )

        destination = extract_dir / filepath.stem
        destination.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(filepath, "r") as archive:

            # Prevent ZIP path traversal.
            for member in archive.infolist():

                target = (destination / member.filename).resolve()

                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(
                        f"Unsafe archive path: {member.filename}"
                    )

            archive.extractall(destination)

        print(f"Extracted: {filename}")

    print("All archives extracted successfully!")


def load_dataset_splits(
    extract_dir: str | Path
) -> dict:
    """
    Load the base, training and testing dataset splits.
    """

    extract_dir = Path(extract_dir)

    datasets = {}

    for split_name, filename in REQUIRED_DATASETS.items():

        folder_name = Path(filename).stem
        folder = extract_dir / folder_name

        datasets[split_name] = load_dataset_folder(folder)

        print(
            f"{split_name.capitalize()} records:",
            len(datasets[split_name])
        )

    return datasets


def create_raw_dataframe(
    base_records: list,
    train_records: list,
    test_records: list
) -> pd.DataFrame:
    """
    Combine all dataset records into one DataFrame.

    Generate binary labels:
        0 = Benign
        1 = Attack
    """

    df_raw = pd.DataFrame(
        base_records + train_records + test_records
    )

    print("Total records:", len(df_raw))

    if "attack_name" not in df_raw.columns:
        raise KeyError(
            "The dataset does not contain 'attack_name'. "
            "Cannot generate attack labels."
        )

    df_raw["label"] = (
        df_raw["attack_name"].notna().astype(int)
    )

    print("\nLabel distribution:")
    print(df_raw["label"].value_counts())

    return df_raw
