# Credit Card Fraud Detection

A machine learning project for detecting potentially fraudulent credit card transactions. The project compares multiple classification models, tunes the best-performing baseline, and evaluates it using metrics suited to an imbalanced dataset.

## Project Overview

Credit card fraud detection is a binary classification task:

- `0` — Legitimate transaction
- `1` — Fraudulent transaction

Because fraudulent transactions are rare, accuracy alone can be misleading. This project emphasizes **Precision–Recall AUC (PR-AUC)**, fraud-class precision and recall, and the confusion matrix to assess the model’s ability to identify fraud while limiting false alarms.

## Dataset

The project uses a credit card fraud dataset from Kaggle.

- **Dataset:** (https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
- **Expected file path:** `data/creditcard.csv`
- **Target column:** `is_fraud`

## Project Workflow

1. Loaded the dataset and performed exploratory data analysis.
2. Examined the class distribution and identified the target imbalance.
3. Removed the transaction identifier and engineered additional risk-related features.
4. Split the data into training and test sets using stratification.
5. Built preprocessing for numerical and categorical features, including imputation, scaling, and one-hot encoding.
6. Trained and compared baseline Logistic Regression, Random Forest, and XGBoost models.
7. Selected Logistic Regression based on its cross-validation PR-AUC performance.
8. Tuned Logistic Regression using `GridSearchCV` with stratified 5-fold cross-validation.
9. Generated out-of-fold training probabilities to select a classification threshold.
10. Evaluated the tuned model on the test set and saved the fitted pipeline and prediction settings as an artifact.

## Feature Engineering

The project creates the following additional features:

- `amount_to_balance_ratio` — transaction amount relative to account balance
- `txn_velocity_ratio` — recent transaction activity relative to time since the previous transaction
- `total_risk_flags` — combined count of selected transaction risk indicators

## Model Selection and Tuning

Three baseline models were compared:

- Logistic Regression
- Random Forest
- XGBoost

**Logistic Regression was selected** based on its cross-validation PR-AUC. It was then tuned using `GridSearchCV` with stratified 5-fold cross-validation and average precision as the scoring metric.

The selected configuration was:

| Hyperparameter        | Selected value |
| `classifier__C`       | `0.1`          |
| `classifier__l1_ratio`| `1.0`          |
| `classifier__solver`  | `liblinear`    |

The selected `l1_ratio` corresponds to L1 regularization. The classification threshold was selected separately using out-of-fold training predictions.

## Evaluation Results

   Metric               Result 

Best 5-fold CV PR-AUC   0.4208 
Test PR-AUC             0.4868 
Selected threshold      0.2111 
Fraud precision         0.52 
Fraud recall            0.47 
Fraud F1-score          0.49 

**Test-set confusion matrix**

           Predicted legitimate | Predicted fraud 

Actual legitimate |     3902    |     30    |
Actual fraud      |      36     |     32    |

At the selected threshold, the model identified 32 of the 68 fraud cases in the test set and flagged 30 legitimate transactions as fraudulent. This illustrates the trade-off between catching more fraud and reducing false alarms.

## Project Structure
```
fraud-detection-xai/
├── data/
│   └── creditcard.csv
├── templates/
│   └── index.html
├── app.py
├── features.py
├── fraud_artifact.joblib
├── main.py
└── README.md
```
## Saved Model Artifact

The project saves a trained artifact containing the fitted preprocessing and classification pipeline, feature information, and the selected threshold. It can be loaded for predictions without retraining, provided the input data contains the expected features and compatible dependencies are installed.
