# AWS CloudTrail Unseen Attack Detection

**Research Paper Replication and Experimental Implementation**

A machine-learning project focused on reproducing a reference study's methodology and evaluating how different machine-learning models perform when detecting AWS CloudTrail attack scenarios that were not represented in the training data.

---

## 1. Project Overview

AWS CloudTrail records activity within an AWS environment, including API calls, resource access, identity-related operations, and other account activities.

Detecting malicious activity in these logs is challenging because an attack may use techniques or API patterns that were not observed during model training.

This project investigates that challenge through a research paper replication and additional experimental evaluation.

The implementation evaluates supervised and unsupervised machine-learning approaches and examines their ability to distinguish benign activity from malicious activity, particularly across previously unseen attack scenarios.

### Project objectives

- Study and reproduce the methodology of the selected reference research paper.
- Prepare and preprocess the AWS CloudTrail dataset.
- Implement and evaluate multiple machine-learning models.
- Separate known and previously unseen attack scenarios.
- Measure model performance using classification and ranking metrics.
- Compare generalization performance across individual unseen attack scenarios.
- Document experimental results and limitations.

> **Research scope:** This repository is a research paper replication and experimental implementation. Additional models and experiments are documented separately from the methodology of the original paper.

---

## 2. Dataset

The project uses an AWS CloudTrail dataset containing **44,798 labeled events**, including benign and adversarial activity.

### Dataset composition

| Dataset component      | Records |
| ---------------------- | ------: |
| Base training data     |  16,495 |
| Labeled training data  |   4,216 |
| Combined training data |  20,711 |
| Testing data           |  24,087 |
| Total records          |  44,798 |

### Combined training distribution

| Class     | Records |
| --------- | ------: |
| Benign    |  20,170 |
| Malicious |     541 |
| Total     |  20,711 |

### Testing distribution

| Class     | Records |
| --------- | ------: |
| Benign    |  21,502 |
| Malicious |   2,585 |
| Total     |  24,087 |

The dataset is imbalanced, with benign events substantially outnumbering malicious events. This makes accuracy alone insufficient for evaluating detection performance.

### Attack scenarios

The experimental evaluation distinguishes between attack scenarios represented during training and scenarios reserved for unseen-attack testing.

**Seen attack scenarios**

- AnonymousS3Calls
- MassGetMultipleBuckets
- MassGetSingleBucket

**Unseen attack scenarios**

- MassPutMultipleBuckets
- MassPutSingleBucket
- MassDeleteMultipleBuckets
- MassDeleteSingleBucket
- AnonymousS3PentestWeirdAPIs
- FullPersistenceCreationChain
- RootFederationTokenGeneration

The seven unseen scenarios are used to assess how well models generalize beyond the attack scenarios represented during training.

**Data leakage precaution:** `attack_name` is reserved for scenario-level evaluation and analysis. It is not used as a predictive model feature.

---

## 3. Machine-Learning Models

Six models are included in the current experimental implementation.

| Model                          | Learning approach                        |
| ------------------------------ | ---------------------------------------- |
| Logistic Regression            | Supervised classification                |
| Random Forest                  | Supervised ensemble learning             |
| XGBoost                        | Gradient-boosted decision trees          |
| Isolation Forest - Original    | Unsupervised anomaly detection           |
| Isolation Forest - Benign Only | Anomaly detection trained on benign data |
| One-Class SVM                  | One-class anomaly detection              |

The models provide different approaches to identifying malicious activity.

The supervised models learn from labeled training examples, while the anomaly-detection approaches investigate deviations from learned benign behavior.

---

## 4. Experimental Methodology

The implementation is organized into the following stages.

### Stage 1: Data preparation

- Load the provided dataset archives.
- Extract and inspect the CloudTrail records.
- Prepare training and testing datasets.
- Perform data cleaning and preprocessing.
- Construct the feature representation used by the models.

### Stage 2: Feature engineering

- Convert CloudTrail event information into model-compatible features.
- Prepare the feature matrices for training and evaluation.
- Maintain separation between predictive features and scenario labels.
- Exclude `attack_name` from predictive features.

### Stage 3: Model training

Train the six implemented models using their respective learning approaches.

### Stage 4: Model evaluation

Evaluate model predictions using:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate (FPR)
- ROC-AUC
- PR-AUC
- Confusion matrix

### Stage 5: Unseen attack evaluation

Evaluate performance on attack scenarios that were not represented in the training scenarios.

The evaluation includes:

- Overall unseen-attack performance.
- Seen-versus-unseen generalization comparison.
- Individual unseen attack scenario analysis.
- Confusion matrices.
- Comparative performance visualizations.

### Stage 6: Result generation

Export model metrics, scenario-level results, and plots for analysis and documentation.

---

## 5. Experimental Results

The following results are from the current implementation and its recorded experiment outputs.

### 5.1 Overall model performance

| Model                          | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------------------ | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression            |   0.8036 |    0.3533 | 1.0000 |   0.5222 |  0.9256 |
| Random Forest                  |   0.9127 |    0.8864 | 0.2143 |   0.3452 |  0.9226 |
| XGBoost                        |   0.9180 |    0.9692 | 0.2433 |   0.3890 |  0.8748 |
| Isolation Forest - Original    |   0.8927 |    0.0000 | 0.0000 |   0.0000 |  0.7079 |
| Isolation Forest - Benign Only |   0.8366 |    0.3447 | 0.5803 |   0.4325 |  0.7913 |
| One-Class SVM                  |   0.8018 |    0.3513 | 1.0000 |   0.5200 |  0.8948 |

### 5.2 Unseen attack performance

The unseen evaluation contains:

- 21,502 benign events.
- 1,910 malicious events from the seven unseen attack scenarios.
- 23,412 total evaluation records.

| Model                          | Precision | Recall | F1-score |    FPR | ROC-AUC |
| ------------------------------ | --------: | -----: | -------: | -----: | ------: |
| Logistic Regression            |    0.2876 | 1.0000 |   0.4467 | 0.2200 |  0.9001 |
| Random Forest                  |    0.4132 | 0.0262 |   0.0492 | 0.0033 |  0.9005 |
| XGBoost                        |    0.2000 | 0.0026 |   0.0052 | 0.0009 |  0.8312 |
| Isolation Forest - Original    |    0.0000 | 0.0000 |   0.0000 | 0.0000 |  0.7264 |
| Isolation Forest - Benign Only |    0.2597 | 0.5236 |   0.3472 | 0.1326 |  0.7979 |
| One-Class SVM                  |    0.2858 | 1.0000 |   0.4445 | 0.2220 |  0.8619 |

### 5.3 Initial observations

- Logistic Regression and One-Class SVM achieved 100% recall on the unseen attack evaluation, but also produced relatively high false positive rates.
- Random Forest and XGBoost achieved low false positive rates, but detected very few unseen malicious events at their evaluated decision thresholds.
- Benign-only Isolation Forest achieved an unseen-attack recall of approximately 52.36%.
- Original Isolation Forest did not identify unseen malicious events at its evaluated threshold.
- ROC-AUC and threshold-dependent classification metrics show different aspects of model performance.

These results demonstrate why unseen-attack evaluation should consider multiple metrics rather than relying on accuracy alone.

**Important:** These are experimental observations from this implementation, not claims about the results reported in the reference paper.

---

## 6. Repository Structure

```text
aws-cloudtrail-unseen-attack-detection/
│
├── data/
│   ├── raw/
│   ├── extracted/
│   └── processed/
│
├── results/
│   ├── metrics/
│   └── plots/
│
├── scripts/
│   ├── prepare_data.py
│   ├── run_experiment.py
│   ├── run_generalization.py
│   ├── test_preprocessing.py
│   ├── train_logistic_regression.py
│   ├── train_random_forest.py
│   └── evaluate_logistic_regression.py
│
├── src/
│   ├── config.py
│   ├── experiment.py
│   │
│   ├── data/
│   │   ├── audit_data.py
│   │   ├── build_features.py
│   │   ├── inspect_data.py
│   │   ├── load_data.py
│   │   ├── prepare_data.py
│   │   └── save_processed.py
│   │
│   ├── evaluation/
│   │   ├── export_generalization.py
│   │   ├── generalization.py
│   │   ├── generalization_plots.py
│   │   ├── metrics.py
│   │   ├── plots.py
│   │   ├── save_results.py
│   │   ├── scenario_analysis.py
│   │   ├── thresholds.py
│   │   └── unseen_attack.py
│   │
│   ├── features/
│   │   └── feature_extraction.py
│   │
│   └── models/
│       ├── isolation_forest.py
│       ├── one_class_svm.py
│       ├── preprocessing.py
│       └── supervised.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

Generated datasets, trained models, and prediction files are kept out of version control where appropriate. Evaluation metrics and visualizations are included in the repository.

---

## 7. Technology Stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib, Seaborn
- **Model persistence:** Joblib
- **Development environment:** Visual Studio Code, Jupyter Notebook / Google Colab

---

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or later, compatible with the project dependencies.
- Git.
- The dataset archives used by the project.

### Clone the repository

```bash
git clone https://github.com/sachi-sr/aws-cloudtrail-unseen-attack-detection.git
cd aws-cloudtrail-unseen-attack-detection
```

### Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Add the dataset

Place the three dataset archives in `data/raw/`:

```text
data/raw/
├── base_a_Train_On.zip
├── train_labeled_a_Train_On.zip
└── labeled_cloudtrail_a_Test_On.zip
```

The dataset files are not included in this repository.

---

## 9. Running the Experiments

### Prepare the data

```bash
python scripts/prepare_data.py
```

### Run the main experiment

```bash
python scripts/run_experiment.py
```

### Run unseen attack generalization evaluation

```bash
python scripts/run_generalization.py
```

The experiment scripts generate evaluation outputs under `results/metrics/` and visualizations under `results/plots/`.

---

## 10. Results and Visualizations

The repository includes generated experimental artifacts.

### Metrics

- `model_metrics_six_models.csv`
- `unseen_attack_metrics_six_models.csv`
- `individual_scenario_metrics_six_models.csv`
- `unseen_attack_model_comparison.csv`
- `unseen_attack_scenario_results.csv`
- `benign_if_fixed_fpr_test_results.csv`
- `ocsvm_fixed_fpr_test_results.csv`
- `ocsvm_validation_fpr_thresholds.csv`

### Plots

- Overall F1 comparison.
- Seen-versus-unseen F1 comparison.
- Individual unseen-attack confusion matrices for all six models.

These files allow the experimental results to be inspected without rerunning the entire pipeline.

---

## 11. Research Limitations and Considerations

The current experiments have several important considerations:

1. **Class imbalance:** Benign and malicious events are not equally represented.
2. **Unseen scenario generalization:** Performance on known attack scenarios does not guarantee performance on unseen attack scenarios.
3. **Decision thresholds:** Precision, recall, F1-score, and FPR depend on the selected classification threshold.
4. **Model trade-offs:** A model with a high ROC-AUC may still perform poorly at a particular decision threshold.
5. **Scenario diversity:** Performance can vary considerably across individual unseen attack scenarios.
6. **Replication fidelity:** Exact reproduction of the reference paper's methodology and reported results must be assessed against the original paper.

---

## 12. Research Paper Reference

**Reference paper:** [Insert exact paper title]

**Authors:** [Insert author names]

**Publication year:** [Insert year]

**Publication venue:** [Insert journal/conference]

**DOI / URL:** [Insert DOI or paper link]

This project should be interpreted as a replication of the selected reference study, accompanied by separately documented implementation experiments and additional evaluation.

---

## 13. Current Project Status

| Component                         | Status      |
| --------------------------------- | ----------- |
| Dataset preparation               | Completed   |
| Feature engineering               | Completed   |
| Supervised model implementation   | Completed   |
| Unsupervised model implementation | Completed   |
| Main experiment execution         | Completed   |
| Unseen attack evaluation          | Completed   |
| Seen-versus-unseen comparison     | Completed   |
| Scenario-level analysis           | Completed   |
| Metrics and visualization export  | Completed   |
| Reference paper fidelity review   | Pending     |
| Final research documentation      | In progress |

---

## 14. Author

**Sachi Srivastava**

Research Paper Replication and Experimental Implementation  
AWS CloudTrail Unseen Attack Detection

[GitHub Repository](https://github.com/sachi-sr/aws-cloudtrail-unseen-attack-detection)
