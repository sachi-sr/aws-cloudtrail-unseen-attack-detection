# AWS CloudTrail Unseen Attack Detection

**Machine Learning-Based Detection and Generalization to Unseen Cyberattacks in AWS CloudTrail Logs**

## Overview

This research project investigates the use of machine learning techniques to detect malicious activity in AWS CloudTrail logs, with a particular focus on identifying **unseen attack scenarios**.

Traditional supervised machine learning models learn patterns from previously observed attacks. However, real-world cloud environments continuously encounter new attack techniques that may not be represented in training data.

The objective of this project is to investigate how supervised learning and anomaly detection approaches can identify both known and previously unseen attack patterns.

The project uses a labeled AWS CloudTrail dataset containing 44,798 events, including 3,126 adversarial events.

## Research Objectives

- Analyze AWS CloudTrail logs to identify malicious activity.
- Develop machine learning models for binary classification of benign and malicious events.
- Investigate the generalization capability of models against attack scenarios absent from training data.
- Explore anomaly detection approaches trained on benign activity.
- Evaluate models using precision, recall, F1-score, ROC-AUC, PR-AUC and False Positive Rate.
- Compare detection performance across individual unseen attack scenarios.

## Dataset

The dataset consists of three source archives:

| Dataset | Records | Purpose |
|---|---:|---|
| Base training data | 16,495 | Benign training events |
| Labeled training data | 4,216 | Training events containing benign and known attacks |
| Labeled testing data | 24,087 | Evaluation events containing known and unseen attacks |
| **Total** | **44,798** | |

### Dataset Distribution

| Category | Training | Testing |
|---|---:|---:|
| Benign | 20,170 | 21,502 |
| Malicious | 541 | 2,585 |
| Total | 20,711 | 24,087 |

### Attack Scenarios

**Seen attack scenarios (training):**
- AnonymousS3Calls
- MassGetMultipleBuckets
- MassGetSingleBucket

**Unseen attack scenarios (testing only):**
- MassPutMultipleBuckets
- MassPutSingleBucket
- MassDeleteMultipleBuckets
- MassDeleteSingleBucket
- AnonymousS3PentestWeirdAPIs
- FullPersistenceCreationChain
- RootFederationTokenGeneration

The dataset split is designed to evaluate whether models trained on known attack scenarios can recognize malicious activity from previously unseen scenarios.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Data manipulation | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Gradient boosting | XGBoost |
| Feature extraction | TF-IDF |
| Data preprocessing | Scikit-learn Pipelines |
| Visualization | Matplotlib, Seaborn |
| Model persistence | Joblib |
| Development environment | Google Colab, VS Code |

## Project Architecture

```text
aws-cloudtrail-unseen-attack-detection/
│
├── data/
│   ├── raw/
│   ├── extracted/
│   └── processed/
│
├── docs/
│
├── notebooks/
│
├── results/
│   ├── metrics/
│   ├── plots/
│   ├── predictions/
│   └── models/
│
├── scripts/
│   ├── prepare_data.py
│   ├── test_preprocessing.py
│   ├── train_logistic_regression.py
│   └── evaluate_logistic_regression.py
│
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── load_data.py
│   │   ├── prepare_data.py
│   │   ├── inspect_data.py
│   │   ├── build_features.py
│   │   ├── audit_data.py
│   │   └── save_processed.py
│   │
│   ├── features/
│   │   └── feature_extraction.py
│   │
│   ├── models/
│   │   ├── preprocessing.py
│   │   ├── supervised.py
│   │   ├── isolation_forest.py
│   │   └── one_class_svm.py
│   │
│   └── evaluation/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Data Processing and Feature Engineering

The initial data preparation pipeline performs:

1. Extraction of the three dataset archives.
2. Loading of CloudTrail JSON records.
3. Metadata and attack scenario inspection.
4. Verification of seen and unseen attack splits.
5. Binary label generation:
   - `0` – Benign
   - `1` – Malicious
6. Duplicate record and data-quality analysis.
7. Feature extraction from CloudTrail events.
8. Saving of processed datasets for model development.

### Feature Categories

The extracted features are organized into three groups:

| Feature category | Examples |
|---|---|
| Numeric | Resource count, event hour, weekday, month |
| Categorical | Event source, event name, AWS region, identity type |
| Text | Resource types, request parameter keys, response element keys, user agent, client host |

### Preprocessing

The preprocessing pipeline uses:

- Median imputation and standard scaling for numeric features.
- Missing-value replacement and One-Hot Encoding for categorical features.
- Combined text representation and TF-IDF vectorization for text features.

TF-IDF configuration:

| Parameter | Value |
|---|---|
| Maximum features | 5,000 |
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Sublinear TF | True |

The preprocessing pipeline is fitted on training data and subsequently applied to testing data to maintain consistent feature representations.

## Machine Learning Models

The project investigates the following approaches:

### 1. Supervised Learning

- Logistic Regression
- Random Forest
- XGBoost

### 2. Anomaly Detection

- Original Isolation Forest
- Benign-Only Isolation Forest
- One-Class Support Vector Machine (OC-SVM)

The supervised models learn from labeled training data, while anomaly detection approaches investigate deviations from learned benign activity patterns.

## Current Experimental Results

### Logistic Regression

The first supervised baseline has been trained and evaluated on the complete test dataset.

| Evaluation metric | Result |
|---|---:|
| Accuracy | 0.8036 |
| Precision | 0.3533 |
| Recall | 1.0000 |
| F1-score | 0.5222 |
| False Positive Rate | 0.2200 |
| ROC-AUC | 0.9256 |
| PR-AUC | 0.6324 |

### Confusion Matrix

| | Predicted Benign | Predicted Attack |
|---|---:|---:|
| Actual Benign | 16,771 | 4,731 |
| Actual Attack | 0 | 2,585 |

### Initial Observations

- The model detected all malicious events in the complete test dataset at the default classification threshold of 0.5.
- The model achieved a recall of 1.0.
- Precision was comparatively low, indicating a substantial number of false-positive predictions.
- The false-positive rate was 22%.
- Further threshold calibration and model comparison are required.

**Note:** These results represent overall test-set performance. They do not establish performance on unseen attack scenarios independently. Unseen-scenario evaluation is a separate part of the research.

## Evaluation Methodology

Models are evaluated using:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of attack predictions |
| Recall | Proportion of attacks detected |
| F1-score | Balance between precision and recall |
| False Positive Rate | Benign events incorrectly classified as attacks |
| ROC-AUC | Ranking performance across classification thresholds |
| PR-AUC | Precision-recall performance across thresholds |

Additional analysis will investigate:

- Seen versus unseen attack detection.
- Detection performance for individual unseen scenarios.
- Confusion matrices.
- Threshold calibration.
- Performance at fixed false-positive rates.
- Comparison between supervised and anomaly detection models.

## Installation and Setup

### Prerequisites

- Python 3.12 or 3.13
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/sachi-sr/aws-cloudtrail-unseen-attack-detection.git
```

```bash
cd aws-cloudtrail-unseen-attack-detection
```

### 2. Create a virtual environment

```bash
py -3.13 -m venv .venv
```

### 3. Activate the environment

Windows CMD:

```cmd
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Add the dataset

Place the three original ZIP archives inside:

```text
data/raw/
```

The expected filenames are:

```text
base_a_Train_On.zip
train_labeled_a_Train_On.zip
labeled_cloudtrail_a_Test_On.zip
```

The original dataset files are not included in this GitHub repository.

## Running the Project

Run commands from the project root with the virtual environment activated.

### Prepare the datasets

```bash
python -m scripts.prepare_data
```

### Validate preprocessing

```bash
python -m scripts.test_preprocessing
```

### Train Logistic Regression

```bash
python -m scripts.train_logistic_regression
```

### Evaluate Logistic Regression

```bash
python -m scripts.evaluate_logistic_regression
```

## Current Development Status

| Component | Status |
|---|---|
| Repository structure and configuration | Completed |
| Dataset extraction and loading | Completed |
| Attack scenario split validation | Completed |
| Data-quality analysis | Completed |
| Feature extraction | Completed |
| Preprocessing pipeline | Completed |
| Logistic Regression training | Completed |
| Logistic Regression evaluation | Completed |
| Random Forest | In progress |
| XGBoost | Planned |
| Original Isolation Forest | Planned |
| Benign-Only Isolation Forest | Planned |
| One-Class SVM | Planned |
| Threshold calibration | Planned |
| Unseen attack evaluation | Planned |
| Comparative analysis and visualization | Planned |

## Research Focus

The central contribution of this project is the investigation of machine learning generalization to unseen AWS attack scenarios.

Rather than evaluating models only on attack types represented in training data, this research separates known and unseen attack scenarios to examine how effectively different learning approaches identify previously unobserved malicious behavior.

The ultimate goal is to understand the strengths and limitations of supervised classification and anomaly detection for cloud security monitoring.

## Author

**Sachi Srivastava**

Machine Learning Research Project

GitHub: [sachi-sr](https://github.com/sachi-sr)

---

*This repository is an ongoing research and implementation project. Experimental results and documentation will be updated as additional models and evaluation stages are completed.*
