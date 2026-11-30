
"""
Prepare the AWS CloudTrail dataset for machine learning.

Pipeline:
1. Extract archives.
2. Load dataset splits.
3. Inspect metadata and validate attack scenarios.
4. Build feature datasets.
5. Audit training and test data.
6. Save processed CSV files.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_DATA_DIR,
    EXTRACTED_DATA_DIR,
    SEEN_ATTACKS,
    UNSEEN_ATTACKS,
)

from src.data.prepare_data import (
    extract_dataset_archives,
    load_dataset_splits,
    create_raw_dataframe,
)

from src.data.inspect_data import (
    print_directory_tree,
    inspect_metadata,
    summarize_attack_scenarios,
    validate_attack_splits,
    analyze_data_quality,
)

from src.data.build_features import (
    build_feature_datasets,
    separate_features_and_labels,
)

from src.data.audit_data import final_dataset_audit

from src.data.save_processed import (
    save_processed_datasets,
    save_test_attack_scenarios,
)


def main():

    print("\n" + "=" * 65)
    print("AWS CLOUDTRAIL DATA PREPARATION")
    print("=" * 65)

    # STEP 1: Extract dataset archives.
    print("\nSTEP 1: EXTRACTING DATASETS")

    extract_dataset_archives(
        RAW_DATA_DIR,
        EXTRACTED_DATA_DIR,
    )

    print_directory_tree(
        EXTRACTED_DATA_DIR,
        max_files=5,
    )

    # STEP 2: Load dataset splits.
    print("\nSTEP 2: LOADING DATASETS")

    datasets = load_dataset_splits(
        EXTRACTED_DATA_DIR,
    )

    base_records = datasets["base"]
    train_records = datasets["train"]
    test_records = datasets["test"]

    print("\nLoaded record counts:")
    print("Base:", len(base_records))
    print("Official training:", len(train_records))
    print("Official testing:", len(test_records))

    # STEP 3: Inspect metadata.
    print("\nSTEP 3: METADATA INSPECTION")

    inspect_metadata(
        base_records,
        "Base training",
    )

    inspect_metadata(
        train_records,
        "Official training",
    )

    inspect_metadata(
        test_records,
        "Official testing",
    )

    summarize_attack_scenarios(
        train_records,
        test_records,
    )

    # STEP 4: Validate seen and unseen attacks.
    print("\nSTEP 4: ATTACK SPLIT VALIDATION")

    split_result = validate_attack_splits(
        train_records,
        test_records,
        SEEN_ATTACKS,
        UNSEEN_ATTACKS,
    )

    if not split_result["valid"]:
        raise RuntimeError(
            "Attack split validation failed. "
            "Inspect the dataset before proceeding."
        )

    # STEP 5: Create combined raw DataFrame.
    print("\nSTEP 5: RAW DATAFRAME CREATION")

    raw_df = create_raw_dataframe(
        base_records,
        train_records,
        test_records,
    )

    print("\nRaw DataFrame shape:", raw_df.shape)

    analyze_data_quality(raw_df)

    # STEP 6: Build feature datasets.
    print("\nSTEP 6: FEATURE EXTRACTION")

    feature_datasets = build_feature_datasets(
        base_records,
        train_records,
        test_records,
    )

    train_df = feature_datasets["train_df"]
    test_df = feature_datasets["test_df"]

    separated = separate_features_and_labels(
        train_df,
        test_df,
    )

    X_train = separated["X_train"]
    y_train = separated["y_train"]

    X_test = separated["X_test"]
    y_test = separated["y_test"]

    # STEP 7: Final dataset audit.
    print("\nSTEP 7: FINAL DATASET AUDIT")

    final_dataset_audit(
        train_df,
        test_df,
        X_train,
        X_test,
    )

    # STEP 8: Save processed datasets.
    print("\nSTEP 8: SAVING PROCESSED DATA")

    save_processed_datasets(
        train_df,
        test_df,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_test_attack_scenarios(test_df)

    print("\n" + "=" * 65)
    print("DATA PREPARATION COMPLETED")
    print("=" * 65)

    print("\nFinal dataset dimensions:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)


if __name__ == "__main__":
    main()
