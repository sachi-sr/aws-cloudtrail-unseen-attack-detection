
"""
Central configuration for AWS CloudTrail unseen attack detection.
"""

from pathlib import Path

# Project root: the directory containing README.md and requirements.txt
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EXTRACTED_DATA_DIR = DATA_DIR / "extracted"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Results directories
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
MODELS_DIR = RESULTS_DIR / "models"

# Required dataset archives from the notebook
REQUIRED_DATASETS = {
    "base": "base_a_Train_On.zip",
    "train": "train_labeled_a_Train_On.zip",
    "test": "labeled_cloudtrail_a_Test_On.zip",
}

# Attack scenarios used for the research experiment
SEEN_ATTACKS = [
    "MassGetMultipleBuckets",
    "AnonymousS3Calls",
    "MassGetSingleBucket",
]

UNSEEN_ATTACKS = [
    "MassPutMultipleBuckets",
    "MassPutSingleBucket",
    "MassDeleteMultipleBuckets",
    "MassDeleteSingleBucket",
    "AnonymousS3PentestWeirdAPIs",
    "FullPersistenceCreationChain",
    "RootFederationTokenGeneration",
]

# Dataset and model settings
TARGET = "label"

LEAKAGE_COLUMNS = [
    "label",
    "attack_name",
    "split",
]

EXCLUDED_FEATURES = [
    "source_ip",
    "eventID",
    "requestID",
    "userIdentity",
    "principalId",
    "accessKeyId",
]

RANDOM_STATE = 42

EXPECTED_TRAIN_RECORDS = 20711
EXPECTED_TEST_RECORDS = 24087

# Feature groups from notebook cells 48–50
NUMERIC_FEATURES = [
    "resource_count",
    "error_message_present",
    "event_hour",
    "event_weekday",
    "event_month",
]

CATEGORICAL_FEATURES = [
    "event_source",
    "event_name",
    "event_type",
    "event_category",
    "aws_region",
    "read_only",
    "management_event",
    "identity_type",
    "session_issuer_type",
    "error_code",
    "tls_version",
]

TEXT_FEATURES = [
    "resource_types",
    "request_parameter_keys",
    "response_element_keys",
    "user_agent",
    "client_host",
]

# TF-IDF settings from notebook cell 57
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_SUBLINEAR_TF = True
