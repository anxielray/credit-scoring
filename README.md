# Credit Scoring Model

Author: Raymond

## Project Overview

The goal of this project is to build a credit scoring model that predicts
the probability that a bank client will default on a loan.

The model must satisfy two requirements:

1. Achieve a ROC-AUC score of at least 0.55
2. Provide interpretable explanations for its predictions

## Dataset

The dataset used in this project is the Home Credit Default Risk dataset.

It contains several relational tables describing:

- client demographic information
- previous loan applications
- credit bureau history
- installment payments
- credit card balances

Main dataset:

application_train.csv

## Project Structure

```sh
credit-scoring
│
├── data
│     ...
│
├── results
│    ├── model
│    │   ├── my_own_model.pkl
│    │   └── model_report.txt
│    │
│    ├── feature_engineering
│    │    └── EDA.ipynb
│    │
│    ├── clients_outputs
│    │
│    └── dashboard
│         └── dashboard.py
├── scripts
│    ├──preprocess.py
│    ├──train.py
│    └── predict.py
├── README.md
├── requirements.txt
├── submission.csv
└── username.txt
```

## Pipeline

The machine learning pipeline consists of several steps.

### 1. Exploratory Data Analysis

EDA is performed in:

results/feature_engineering/EDA.ipynb

The analysis includes:

- dataset exploration
- missing value analysis
- feature distributions
- correlation analysis
- exploration of relational tables

### 2. Feature Engineering

Feature engineering includes:

- credit-to-income ratio
- annuity-to-income ratio
- employment duration ratio

Missing values are handled using median imputation.

### 3. Data Preprocessing

The preprocessing pipeline includes:

- categorical encoding (one-hot encoding)
- missing value imputation
- feature scaling

### 4. Model Training

The model used is:

RandomForestClassifier

Training script:

scripts/train.py

### 5. Prediction

Predictions on the test dataset are generated using:

scripts/predict.py

This script creates the Kaggle submission file:

submission.csv

### 6. Evaluation Metric

The evaluation metric used is ROC-AUC.

Accuracy is not suitable for this dataset because the classes are
highly imbalanced.

## How to Run

Install dependencies:

pip install -r requirements.txt

Train model:

python scripts/train.py

Generate predictions:

python scripts/predict.py

## Kaggle Submission

The submission file follows the format:

SK_ID_CURR,TARGET

TARGET represents the predicted probability of default.

## Future Improvements

Possible improvements include:

- advanced feature engineering
- gradient boosting models
- cross validation
- deeper integration of relational datasets

## Model Interpretability

Two levels of interpretability are implemented:

### Global Interpretability

Feature importance from the trained RandomForest model
shows which variables influence predictions the most.

### Local Interpretability

SHAP values explain individual predictions.

Client reports are generated in:

results/clients_outputs/

## Client Analysis

Three example clients are analyzed:

- correct prediction from training dataset
- incorrect prediction from training dataset
- client from test dataset

Each report includes:

- predicted default probability
- SHAP explanation
- client feature visualization

## Dashboard (Optional)

A Dash dashboard is available in:

results/dashboard/dashboard.py

The dashboard allows interactive exploration of predictions
by entering a client ID.

## Kaggle Submission

Predictions are generated using:

python scripts/predict.py

This produces:

submission.csv

The file can be uploaded to the Kaggle competition
"Home Credit Default Risk".

Evaluation metric: ROC-AUC
